import os
import glob
import json
import math
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split
from ultralytics import YOLO

# ==========================================
# 0. 설정
# ==========================================
RESULTS_DIR = Path('results')
IMAGES_DIR = RESULTS_DIR / 'originals'
DATASET_ROOT = Path('datasets/vda_data')
RUN_PROJECT = 'vda_training'
RUN_NAME = 'split_side_run_fixed_v2'
SPLIT_RECORD_PATH = DATASET_ROOT / 'split_record.json'
DATASET_REPORT_PATH = DATASET_ROOT / 'dataset_report.csv'
DATASET_ISSUES_PATH = DATASET_ROOT / 'dataset_issues.csv'

VAL_RATIO = 0.20
SPLIT_SEED = 42
TRAIN_SEED = 42
EPOCHS = 300
IMGSZ = 640
BATCH = 8          # VRAM 되면 8부터, 여유 있으면 16도 가능
PATIENCE = 80
WORKERS = 4        # Windows에서 문제 없으면 4~8 권장
DEVICE = 0         # GPU가 없으면 Ultralytics가 알아서 fallback 할 수 있음
BASE_MODEL = 'yolov8n-pose.pt'

# 좌/우 분리 클래스
CLASS_MAP = {
    'R-ACA': 0, 'L-ACA': 1,
    'R-MCA': 2, 'L-MCA': 3,
    'R-ICA': 4, 'L-ICA': 5,
    'R-PCA': 6, 'L-PCA': 7,
    'R-SCA': 8, 'L-SCA': 9,
    'None-BA': 10,
}

VALID_TYPES = {'ACA', 'MCA', 'ICA', 'PCA', 'SCA', 'BA'}
VALID_SIDES = {'R', 'L', 'None'}
REQUIRED_COLUMNS = {
    'Image', 'Type', 'Side', 'P1_x', 'P1_y', 'P2_x', 'P2_y'
}


# ==========================================
# 1. 유틸
# ==========================================
def normalize_type(value):
    if pd.isna(value):
        return None
    value = str(value).strip().upper()
    return value if value in VALID_TYPES else None



def normalize_side(value, v_type):
    if v_type == 'BA':
        return 'None'
    if pd.isna(value):
        return None
    raw = str(value).strip()
    upper = raw.upper()
    if upper in {'R', 'RIGHT'}:
        return 'R'
    if upper in {'L', 'LEFT'}:
        return 'L'
    if raw == 'None' or upper == 'NONE':
        return 'None'
    return None



def clamp(v, lo, hi):
    return max(lo, min(hi, v))



def safe_float(value):
    try:
        return float(value)
    except Exception:
        return None



def resolve_image_path(img_name: str):
    clean_name = os.path.basename(str(img_name))
    candidates = [
        IMAGES_DIR / clean_name,
        IMAGES_DIR / f'{clean_name}.jpg',
        IMAGES_DIR / f'{clean_name}.png',
        IMAGES_DIR / f'{clean_name}.jpeg',
        IMAGES_DIR / f'{clean_name}.tif',
        IMAGES_DIR / f'{clean_name}.tiff',
        IMAGES_DIR / f'{clean_name}.bmp',
    ]
    for path in candidates:
        if path.exists():
            return path
    return None



def make_class_name(v_type: str, v_side: str):
    if v_type == 'BA':
        return 'None-BA'
    return f'{v_side}-{v_type}'



def compute_box_from_line(p1x, p1y, p2x, p2y, w, h):
    line_len = math.hypot(p2x - p1x, p2y - p1y)
    margin = clamp(line_len * 0.25, 10.0, 28.0)

    min_x = min(p1x, p2x) - margin
    max_x = max(p1x, p2x) + margin
    min_y = min(p1y, p2y) - margin
    max_y = max(p1y, p2y) + margin

    min_x = clamp(min_x, 0.0, w - 1.0)
    max_x = clamp(max_x, 0.0, w - 1.0)
    min_y = clamp(min_y, 0.0, h - 1.0)
    max_y = clamp(max_y, 0.0, h - 1.0)

    center_x = (min_x + max_x) / 2.0
    center_y = (min_y + max_y) / 2.0
    box_w = max_x - min_x
    box_h = max_y - min_y
    return center_x, center_y, box_w, box_h


# ==========================================
# 2. CSV 로드 및 정리
# ==========================================
def load_all_csvs():
    csv_files = sorted(glob.glob(str(RESULTS_DIR / 'data_*.csv')))
    if not csv_files:
        raise FileNotFoundError('results/data_*.csv 파일을 찾을 수 없습니다.')

    frames = []
    for path in csv_files:
        try:
            df = pd.read_csv(path)
        except Exception as e:
            print(f'⚠️ CSV 읽기 실패: {path} | {e}')
            continue

        missing = REQUIRED_COLUMNS - set(df.columns)
        if missing:
            print(f'⚠️ 필수 컬럼 누락으로 스킵: {path} | missing={sorted(missing)}')
            continue

        df = df.copy()
        df['__source_csv'] = os.path.basename(path)
        frames.append(df)

    if not frames:
        raise RuntimeError('유효한 CSV를 하나도 읽지 못했습니다.')

    full_df = pd.concat(frames, ignore_index=True)
    print(f'📄 CSV rows: {len(full_df)}')
    return full_df



def clean_annotations(full_df: pd.DataFrame):
    issues = []
    cleaned_rows = []

    for _, row in full_df.iterrows():
        image_name = os.path.basename(str(row.get('Image', '')).strip())
        v_type = normalize_type(row.get('Type'))
        v_side = normalize_side(row.get('Side'), v_type)
        p1x = safe_float(row.get('P1_x'))
        p1y = safe_float(row.get('P1_y'))
        p2x = safe_float(row.get('P2_x'))
        p2y = safe_float(row.get('P2_y'))

        reason = None
        if not image_name:
            reason = 'missing_image'
        elif v_type is None:
            reason = 'invalid_type'
        elif v_side is None:
            reason = 'invalid_side'
        elif None in {p1x, p1y, p2x, p2y}:
            reason = 'invalid_coords'
        elif math.hypot(p2x - p1x, p2y - p1y) < 3:
            reason = 'too_short_line'

        if reason is not None:
            issues.append({
                'reason': reason,
                'source_csv': row.get('__source_csv', ''),
                'Image': image_name,
                'Type': row.get('Type', ''),
                'Side': row.get('Side', ''),
                'P1_x': row.get('P1_x', ''),
                'P1_y': row.get('P1_y', ''),
                'P2_x': row.get('P2_x', ''),
                'P2_y': row.get('P2_y', ''),
            })
            continue

        cleaned_rows.append({
            'Image': image_name,
            'Type': v_type,
            'Side': v_side,
            'P1_x': p1x,
            'P1_y': p1y,
            'P2_x': p2x,
            'P2_y': p2y,
            '__source_csv': row.get('__source_csv', ''),
        })

    cleaned_df = pd.DataFrame(cleaned_rows)
    issues_df = pd.DataFrame(issues)

    if cleaned_df.empty:
        raise RuntimeError('정리 후 남은 유효 라벨이 없습니다.')

    before = len(cleaned_df)
    cleaned_df[['P1_x_r', 'P1_y_r', 'P2_x_r', 'P2_y_r']] = cleaned_df[['P1_x', 'P1_y', 'P2_x', 'P2_y']].round(1)
    cleaned_df = cleaned_df.drop_duplicates(
        subset=['Image', 'Type', 'Side', 'P1_x_r', 'P1_y_r', 'P2_x_r', 'P2_y_r'],
        keep='last'
    ).drop(columns=['P1_x_r', 'P1_y_r', 'P2_x_r', 'P2_y_r'])
    removed = before - len(cleaned_df)

    print(f'✅ 유효 라벨 rows: {len(cleaned_df)}')
    print(f'🧹 중복 제거 rows: {removed}')
    if not issues_df.empty:
        print(f'⚠️ 제외 rows: {len(issues_df)}')

    return cleaned_df, issues_df


# ==========================================
# 3. 분할 고정
# ==========================================
def load_or_create_split(unique_images):
    unique_images = sorted(set(unique_images))
    DATASET_ROOT.mkdir(parents=True, exist_ok=True)

    if SPLIT_RECORD_PATH.exists():
        with open(SPLIT_RECORD_PATH, 'r', encoding='utf-8') as f:
            record = json.load(f)
        train_imgs = set(record.get('train', []))
        val_imgs = set(record.get('val', []))

        known = train_imgs | val_imgs
        current = set(unique_images)
        new_images = sorted(current - known)
        missing_images = sorted(known - current)

        if missing_images:
            print(f'⚠️ split 기록엔 있는데 현재 데이터엔 없는 이미지: {len(missing_images)}')

        if new_images:
            print(f'🆕 새 이미지 {len(new_images)}장을 기존 split 규칙에 따라 추가 배정')
            if len(new_images) < 5:
                train_add, val_add = new_images, []
            else:
                train_add, val_add = train_test_split(new_images, test_size=VAL_RATIO, random_state=SPLIT_SEED)
            train_imgs.update(train_add)
            val_imgs.update(val_add)

        train_final = sorted(current & train_imgs)
        val_final = sorted(current & val_imgs)
    else:
        if len(unique_images) < 5:
            train_final, val_final = unique_images, []
        else:
            train_final, val_final = train_test_split(unique_images, test_size=VAL_RATIO, random_state=SPLIT_SEED)
            train_final = sorted(train_final)
            val_final = sorted(val_final)

    split_record = {
        'seed': SPLIT_SEED,
        'train': train_final,
        'val': val_final,
    }
    with open(SPLIT_RECORD_PATH, 'w', encoding='utf-8') as f:
        json.dump(split_record, f, ensure_ascii=False, indent=2)

    print(f'🖼️ train: {len(train_final)}장 | val: {len(val_final)}장')
    return train_final, val_final


# ==========================================
# 4. 데이터셋 생성
# ==========================================
def reset_dataset_dirs():
    if DATASET_ROOT.exists():
        shutil.rmtree(DATASET_ROOT)
    for split in ['train', 'val']:
        (DATASET_ROOT / 'images' / split).mkdir(parents=True, exist_ok=True)
        (DATASET_ROOT / 'labels' / split).mkdir(parents=True, exist_ok=True)



def write_dataset_report(df: pd.DataFrame, issues_df: pd.DataFrame):
    DATASET_ROOT.mkdir(parents=True, exist_ok=True)

    report = df.groupby(['Type', 'Side']).size().reset_index(name='count')
    report.to_csv(DATASET_REPORT_PATH, index=False, encoding='utf-8-sig')
    if not issues_df.empty:
        issues_df.to_csv(DATASET_ISSUES_PATH, index=False, encoding='utf-8-sig')



def build_label_lines_for_image(img_rows, w, h, image_name, issues_accum):
    lines = []
    for _, row in img_rows.iterrows():
        class_name = make_class_name(row['Type'], row['Side'])
        if class_name not in CLASS_MAP:
            issues_accum.append({'Image': image_name, 'reason': 'unknown_class', 'class_name': class_name})
            continue

        p1x, p1y, p2x, p2y = row['P1_x'], row['P1_y'], row['P2_x'], row['P2_y']

        p1x = clamp(p1x, 0.0, w - 1.0)
        p1y = clamp(p1y, 0.0, h - 1.0)
        p2x = clamp(p2x, 0.0, w - 1.0)
        p2y = clamp(p2y, 0.0, h - 1.0)

        cx, cy, bw, bh = compute_box_from_line(p1x, p1y, p2x, p2y, w, h)
        if bw <= 1 or bh <= 1:
            issues_accum.append({'Image': image_name, 'reason': 'degenerate_box'})
            continue

        line = (
            f"{CLASS_MAP[class_name]} "
            f"{cx / w:.6f} {cy / h:.6f} {bw / w:.6f} {bh / h:.6f} "
            f"{p1x / w:.6f} {p1y / h:.6f} 2 {p2x / w:.6f} {p2y / h:.6f} 2\n"
        )
        lines.append(line)
    return lines



def process_split(image_list, df, split_name):
    count = 0
    issues = []
    for image_name in image_list:
        src_path = resolve_image_path(image_name)
        if src_path is None:
            issues.append({'Image': image_name, 'reason': 'image_not_found'})
            continue

        img = cv2.imread(str(src_path))
        if img is None:
            issues.append({'Image': image_name, 'reason': 'cv2_read_failed'})
            continue

        h, w = img.shape[:2]
        dst_image_name = src_path.name
        dst_img_path = DATASET_ROOT / 'images' / split_name / dst_image_name
        shutil.copy2(src_path, dst_img_path)

        img_rows = df[df['Image'].map(lambda x: os.path.basename(str(x))) == image_name].copy()
        label_lines = build_label_lines_for_image(img_rows, w, h, image_name, issues)
        if not label_lines:
            issues.append({'Image': image_name, 'reason': 'no_valid_labels_after_filter'})
            try:
                dst_img_path.unlink(missing_ok=True)
            except Exception:
                pass
            continue

        label_path = DATASET_ROOT / 'labels' / split_name / f'{src_path.stem}.txt'
        with open(label_path, 'w', encoding='utf-8') as f:
            f.writelines(label_lines)
        count += 1

    print(f'   -> {split_name}: {count}장 변환 성공')
    return issues



def write_data_yaml():
    yaml_content = {
        'path': str(DATASET_ROOT.resolve()),
        'train': 'images/train',
        'val': 'images/val',
        'kpt_shape': [2, 3],
        'flip_idx': [0, 1],
        'names': {v: k for k, v in CLASS_MAP.items()},
    }
    with open(DATASET_ROOT / 'data.yaml', 'w', encoding='utf-8') as f:
        yaml.safe_dump(yaml_content, f, allow_unicode=True, sort_keys=False)



def prepare_dataset():
    full_df = load_all_csvs()
    cleaned_df, issues_df = clean_annotations(full_df)

    reset_dataset_dirs()
    write_dataset_report(cleaned_df, issues_df)

    unique_images = sorted(cleaned_df['Image'].map(lambda x: os.path.basename(str(x))).unique())
    print(f'🖼️ 총 라벨링 이미지: {len(unique_images)}장')
    train_imgs, val_imgs = load_or_create_split(unique_images)

    split_issues = []
    split_issues.extend(process_split(train_imgs, cleaned_df, 'train'))
    split_issues.extend(process_split(val_imgs, cleaned_df, 'val'))

    if split_issues:
        extra_issues = pd.DataFrame(split_issues)
        merged_issues = pd.concat([issues_df, extra_issues], ignore_index=True) if not issues_df.empty else extra_issues
        merged_issues.to_csv(DATASET_ISSUES_PATH, index=False, encoding='utf-8-sig')

    write_data_yaml()
    print('✅ 데이터셋 준비 완료')
    return True


# ==========================================
# 5. 학습
# ==========================================
def run_training():
    print('🚀 YOLOv8-Pose 학습 시작 (추천 설정 반영) ...')
    model = YOLO(BASE_MODEL)

    results = model.train(
        data=str((DATASET_ROOT / 'data.yaml').resolve()),
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        project=RUN_PROJECT,
        name=RUN_NAME,
        seed=TRAIN_SEED,
        deterministic=True,
        patience=PATIENCE,
        workers=WORKERS,
        device=DEVICE,
        pretrained=True,
        exist_ok=True,
        # 좌/우 클래스를 분리하므로 flip은 둘 다 끔
        fliplr=0.0,
        flipud=0.0,
        # 기하 변환은 약하게 유지
        degrees=4.0,
        translate=0.04,
        scale=0.12,
        shear=0.0,
        perspective=0.0,
        # 해부학적 구조를 깨는 강한 합성 증강은 끔
        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,
        close_mosaic=999,
        # 대신 밝기/채도/명도 쪽을 약간 강화
        hsv_h=0.015,
        hsv_s=0.40,
        hsv_v=0.30,
        erasing=0.0,
        plots=True,
        save=True,
        verbose=True,
    )
    print(f'✨ 학습 완료! 결과: {RUN_PROJECT}/{RUN_NAME}')
    return results


if __name__ == '__main__':
    ok = prepare_dataset()
    if ok:
        run_training()

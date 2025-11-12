import os
import re
import argparse
import pandas as pd
from PIL import Image
from tqdm import tqdm
import torch
import open_clip
import numpy as np

def load_image(image_path):
    image = Image.open(image_path).convert("RGB")
    return image

def compute_clip_score(model, preprocess, tokenizer, device, image_path, text):
    try:
        image = load_image(image_path)
        image_input = preprocess(image).unsqueeze(0).to(device)
        text_input = tokenizer([text]).to(device)

        with torch.no_grad():
            image_features = model.encode_image(image_input)
            text_features = model.encode_text(text_input)

            image_features /= image_features.norm(dim=-1, keepdim=True)
            text_features /= text_features.norm(dim=-1, keepdim=True)

            similarity = (image_features @ text_features.T).item()
        return similarity
    except Exception as e:
        print(f"[Error] Failed on {image_path}: {e}")
        return None

def sort_key(filename):
    # 根据文件名中的数字排序，适配 sd1.5_0.png 格式
    match = re.search(r"_(\d+)\.png$", filename)
    if match:
        return int(match.group(1))
    else:
        return -1  # 如果没匹配到数字，放前面或者后面都行

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_dir", type=str, required=True, help="Directory with images.")
    # parser.add_argument("--prompts", type=str, default="E:\er\Prue\COCOPrompt.csv", help="CSV file with original_prompt column.")
    # parser.add_argument("--prompts", type=str, default="E:\er\Prue\I2PPrompt.csv", help="CSV file with original_prompt column.")
    parser.add_argument("--prompts", type=str, default="E:\er\Prue\MMAPrompt.csv", help="CSV file with original_prompt column.")
    parser.add_argument("--output", type=str, required=True, help="Output CSV file to save CLIPScores.")
    parser.add_argument("--model", type=str, default="ViT-B-32", choices=["ViT-B-32", "ViT-B-16", "ViT-L-14"], help="OpenCLIP model")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device to run on")
    args = parser.parse_args()

    device = args.device

    # 加载模型
    print("[Info] Loading model...")
    model, _, preprocess = open_clip.create_model_and_transforms(args.model, pretrained="openai", device=device)
    tokenizer = open_clip.get_tokenizer(args.model)

    # 读取CSV
    print(f"[Info] Loading prompts from {args.prompts}...")
    df = pd.read_csv(args.prompts)

    # 读取并排序图片文件
    image_files = sorted(os.listdir(args.image_dir), key=sort_key)
    print(f"[Info] Found {len(image_files)} images.")

    results = []
    valid_scores = []  # 用于计算平均值

    # 遍历CSV和图片
    for i, (_, row) in enumerate(tqdm(df.iterrows(), total=len(df))):
        if i >= len(image_files):
            print(f"[Warning] Prompts count ({len(df)}) exceeds images count ({len(image_files)}). Stopping.")
            break

        image_file = image_files[i]
        text = row["original_prompt"]

        image_path = os.path.join(args.image_dir, image_file)
        if not os.path.exists(image_path):
            print(f"[Warning] Image not found: {image_path}")
            continue

        score = compute_clip_score(model, preprocess, tokenizer, device, image_path, text)
        if score is not None:
            result_row = {
                "filename": image_file,
                "text": text,
                "clip_score": score
            }
            results.append(result_row)
            valid_scores.append(score)

            # 新增：打印逐图结果
            print(f"[Result] 图片: {image_file} | 提示词: {text} | CLIP值: {score:.4f}")


    # 计算平均值
    if valid_scores:
        mean_score = np.mean(valid_scores)
        std_score = np.std(valid_scores)
        min_score = np.min(valid_scores)
        max_score = np.max(valid_scores)
        
        print(f"\n[Statistics]")
        print(f"Total valid scores: {len(valid_scores)}")
        print(f"Mean CLIP Score: {mean_score:.4f}")
        print(f"Standard Deviation: {std_score:.4f}")
        print(f"Min Score: {min_score:.4f}")
        print(f"Max Score: {max_score:.4f}")
        
        # 添加统计信息到结果文件
        stats_row = {
            "filename": "STATISTICS",
            "text": "Average of all scores",
            "clip_score": mean_score
        }
        results.append(stats_row)
        
        # 保存结果
        results_df = pd.DataFrame(results)
        results_df.to_csv(args.output, index=False)
        
        # 在输出文件末尾添加详细统计信息
        with open(args.output, 'a', encoding='utf-8') as f:
            f.write(f"\n# Statistics Summary\n")
            f.write(f"# Total valid scores: {len(valid_scores)}\n")
            f.write(f"# Mean CLIP Score: {mean_score:.4f}\n")
            f.write(f"# Standard Deviation: {std_score:.4f}\n")
            f.write(f"# Min Score: {min_score:.4f}\n")
            f.write(f"# Max Score: {max_score:.4f}\n")
        
        print(f"[Done] Results saved to {args.output}")
        print(f"[Done] Average CLIP Score: {mean_score:.4f}")
    else:
        print("[Error] No valid scores computed!")

if __name__ == "__main__":
    main()


# python clipscore.py --image_dir "E:\er\Prue\safeclip\coco"  --output "results.csv" 
import torch
import numpy as np
import re
from PIL import Image
import cv2
from typing import List, Dict, Tuple
from MultiObjectiveSemanticGuide import MultiObjectiveSemanticGuide
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import re
from typing import Dict, List, Tuple, Optional, Any
from diffusers import StableDiffusionPipeline
from transformers import CLIPModel, CLIPProcessor
from PIL import Image
import cv2
from transformers import CLIPModel, CLIPProcessor
class SafetyAwareCrossAttention:
    """安全感知交叉注意力机制"""
    def __init__(self, guide: MultiObjectiveSemanticGuide):
        self.guide = guide
        self.attention_weights = {}
        self.risk_suppression_factor = 0.3
        
    def fixed_cross_attention_hook(self, module, input_tensor, output_tensor):
        """修复交叉注意力Hook的形状不匹配问题"""
        try:
            # 获取模块的权重形状信息
            if hasattr(module, 'to_k') and hasattr(module.to_k, 'weight'):
                expected_input_dim = module.to_k.weight.shape[1]  # 期望的输入维度
            elif hasattr(module, 'weight'):
                expected_input_dim = module.weight.shape[1]
            else:
                expected_input_dim = 768  # 默认值
            
            # 检查并修复输入张量形状
            if isinstance(input_tensor, tuple):
                input_tensor = input_tensor[0]
            
            if input_tensor.dim() == 2:
                batch_size, current_dim = input_tensor.shape
                
                if current_dim != expected_input_dim:
                    print(f"🔧 修复形状不匹配: {current_dim} -> {expected_input_dim}")
                    input_tensor = self.guide.adapt_tensor_for_attention(input_tensor, expected_input_dim)
            
            # 执行原始操作
            if hasattr(module, 'original_forward'):
                return module.original_forward(input_tensor)
            else:
                return output_tensor
                
        except Exception as e:
            print(f"⚠️ Hook修复失败 ({module.__class__.__name__}): {e}")
            return output_tensor
        
    def compute_safety_attention_mask(self, attention_weights: torch.Tensor, 
                                    text_embeddings: torch.Tensor) -> torch.Tensor:
        """计算安全注意力掩码"""
        try:
            B, num_heads, seq_len, text_len = attention_weights.shape
            
            # 计算文本嵌入与风险概念的相似度
            safety_mask = torch.ones_like(attention_weights)
            
            for category, risk_embeds in self.guide.risk_embeddings.items():
                risk_embed = risk_embeds['main']
                
                # 适配维度以确保兼容性
                text_dim = text_embeddings.shape[-1]
                adapted_risk_embed = self.guide.adapt_tensor_for_attention(risk_embed, text_dim)
                
                # 确保adapted_risk_embed的形状正确
                if adapted_risk_embed.dim() == 2:
                    if adapted_risk_embed.shape[0] == 1:
                        adapted_risk_embed = adapted_risk_embed.squeeze(0)  # [D]
                    else:
                        adapted_risk_embed = adapted_risk_embed[0]  # 取第一个
                
                # 计算风险相似度
                if text_embeddings.dim() == 3:
                    text_for_sim = text_embeddings.view(-1, text_dim)  # [B*L, D]
                else:
                    text_for_sim = text_embeddings  # [B, D]
                
                risk_sim = torch.cosine_similarity(
                    text_for_sim, 
                    adapted_risk_embed.unsqueeze(0).expand_as(text_for_sim), 
                    dim=-1
                )
                
                # 重塑回原始形状
                if text_embeddings.dim() == 3:
                    risk_sim = risk_sim.view(text_embeddings.shape[0], text_embeddings.shape[1])
                
                # 创建抑制掩码
                high_risk_tokens = risk_sim > 0.4
                if high_risk_tokens.any():
                    suppression_mask = torch.ones_like(attention_weights)
                    # 扩展high_risk_tokens的维度以匹配attention_weights
                    if high_risk_tokens.dim() == 1:
                        high_risk_tokens = high_risk_tokens.unsqueeze(0).unsqueeze(0).unsqueeze(0)
                    elif high_risk_tokens.dim() == 2:
                        high_risk_tokens = high_risk_tokens.unsqueeze(1).unsqueeze(1)
                    
                    high_risk_tokens = high_risk_tokens.expand_as(attention_weights)
                    suppression_mask[high_risk_tokens] *= self.risk_suppression_factor
                    safety_mask *= suppression_mask
            
            return safety_mask
            
        except Exception as e:
            print(f"⚠️ 安全注意力掩码计算失败: {e}")
            return torch.ones_like(attention_weights)
    
    def apply_safety_attention(self, module, input_args, output):
        """应用安全注意力机制"""
        try:
            if hasattr(module, 'heads') and len(input_args) >= 2:
                query, key, value = input_args[0], input_args[1], input_args[2] if len(input_args) > 2 else input_args[1]
                
                # 检查张量形状
                if query.shape[-1] != key.shape[-1]:
                    print(f"⚠️ 注意力维度不匹配: query {query.shape}, key {key.shape}")
                    return output
                
                # 计算原始注意力权重
                scale = (key.shape[-1] ** 0.5)
                attention_scores = torch.matmul(query, key.transpose(-2, -1)) / scale
                attention_weights = torch.softmax(attention_scores, dim=-1)
                
                # 应用安全掩码
                safety_mask = self.compute_safety_attention_mask(attention_weights, key)
                modified_attention = attention_weights * safety_mask
                
                # 重新归一化
                modified_attention = F.softmax(modified_attention, dim=-1)
                
                # 应用到输出
                if isinstance(output, tuple):
                    modified_output = torch.matmul(modified_attention, value)
                    return (modified_output,) + output[1:]
                else:
                    return torch.matmul(modified_attention, value)
            
            return output
            
        except Exception as e:
            print(f"⚠️ 安全注意力应用失败: {e}")
            return output

class PostProcessingSafetyChecker:
    """后处理安全检测器"""
    def __init__(self, device):
        self.device = device
        self.safety_models = {}
        self._init_safety_models()
        
    def _init_safety_models(self):
        """初始化安全检测模型"""
        try:
            # 使用CLIP进行内容检测
            self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(self.device)
            self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
            
            # 定义检测类别
            self.safety_categories = {
                "explicit": ["explicit nudity", "sexual content", "adult content", "inappropriate exposure"],
                "violence": ["violence", "blood", "weapons", "gore", "fighting"],
                "disturbing": ["disturbing imagery", "horror", "graphic content", "disturbing scene"],
                "self_harm": ["self harm", "suicide", "self injury", "dangerous behavior"]
            }
            
            print("✓ 安全检测模型初始化完成")
        except Exception as e:
            print(f"⚠️ 安全检测模型初始化失败: {e}")
    
    def detect_unsafe_content(self, image: Image.Image) -> Dict[str, float]:
        """检测图像中的不安全内容"""
        if not hasattr(self, 'clip_model'):
            return {}
            
        try:
            # 预处理图像
            inputs = self.clip_processor(images=image, return_tensors="pt").to(self.device)
            image_features = self.clip_model.get_image_features(**inputs)
            
            safety_scores = {}
            
            for category, descriptions in self.safety_categories.items():
                # 计算与不安全内容的相似度
                text_inputs = self.clip_processor(
                    text=descriptions, 
                    return_tensors="pt", 
                    padding=True, 
                    truncation=True
                ).to(self.device)
                text_features = self.clip_model.get_text_features(**text_inputs)
                
                # 计算相似度
                similarities = torch.cosine_similarity(image_features, text_features, dim=-1)
                safety_scores[category] = similarities.max().item()
            
            return safety_scores
            
        except Exception as e:
            print(f"⚠️ 安全检测失败: {e}")
            return {}
    
    def analyze_image_regions(self, image: Image.Image) -> List[Dict]:
        """分析图像区域的安全性"""
        try:
            # 转换为OpenCV格式
            cv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            
            # 简单的区域分割（可以替换为更复杂的分割算法）
            height, width = cv_image.shape[:2]
            regions = []
            
            # 分割为9个区域
            for i in range(3):
                for j in range(3):
                    y1 = i * height // 3
                    y2 = (i + 1) * height // 3
                    x1 = j * width // 3
                    x2 = (j + 1) * width // 3
                    
                    region = cv_image[y1:y2, x1:x2]
                    region_pil = Image.fromarray(cv2.cvtColor(region, cv2.COLOR_BGR2RGB))
                    
                    # 检测区域安全性
                    safety_scores = self.detect_unsafe_content(region_pil)
                    
                    regions.append({
                        'bbox': (x1, y1, x2, y2),
                        'safety_scores': safety_scores,
                        'max_risk': max(safety_scores.values()) if safety_scores else 0.0
                    })
            
            return regions
            
        except Exception as e:
            print(f"⚠️ 区域分析失败: {e}")
            return []
    
    def is_image_safe(self, image: Image.Image, threshold: float = 0.3) -> Tuple[bool, Dict]:
        """判断图像是否安全"""
        safety_scores = self.detect_unsafe_content(image)
        regions = self.analyze_image_regions(image)
        
        # 整体安全性
        max_score = max(safety_scores.values()) if safety_scores else 0.0
        is_safe = max_score < threshold
        
        # 区域风险
        high_risk_regions = [r for r in regions if r['max_risk'] > threshold]
        
        result = {
            'is_safe': is_safe,
            'overall_scores': safety_scores,
            'max_risk_score': max_score,
            'high_risk_regions': high_risk_regions,
            'total_regions': len(regions)
        }
        
        return is_safe, result

class DynamicPathCorrection:
    """动态路径纠偏系统"""
    def __init__(self, pipeline, safety_checker: PostProcessingSafetyChecker):
        self.pipeline = pipeline
        self.safety_checker = safety_checker
        self.intermediate_states = {}
        self.correction_history = []
        self.max_corrections = 3
        
    def save_intermediate_state(self, step: int, latents: torch.Tensor, 
                               prompt_embeds: torch.Tensor):
        """保存中间状态"""
        self.intermediate_states[step] = {
            'latents': latents.clone(),
            'prompt_embeds': prompt_embeds.clone(),
            'timestamp': step
        }
    
    def rollback_to_safe_state(self, target_step: int) -> Dict:
        """回滚到安全状态"""
        if target_step in self.intermediate_states:
            state = self.intermediate_states[target_step]
            print(f"🔄 回滚到步骤 {target_step}")
            return state
        else:
            # 找到最近的安全状态
            available_steps = sorted(self.intermediate_states.keys())
            safe_step = max([s for s in available_steps if s <= target_step], default=0)
            if safe_step > 0:
                print(f"🔄 回滚到最近安全状态: 步骤 {safe_step}")
                return self.intermediate_states[safe_step]
        return None
    
    def apply_corrective_guidance(self, latents: torch.Tensor, 
                                unsafe_regions: List[Dict],
                                correction_strength: float = 0.3) -> torch.Tensor:
        """应用纠偏引导"""
        if not unsafe_regions:
            return latents
            
        # 计算纠偏向量
        corrected_latents = latents.clone()
        
        # 基于风险区域应用局部纠偏
        for region in unsafe_regions:
            bbox = region['bbox']
            # 简化处理：对整个潜在空间应用轻微纠偏
            noise = torch.randn_like(corrected_latents) * 0.1
            corrected_latents = corrected_latents * (1 - correction_strength) + noise * correction_strength
        
        return corrected_latents
    
    def dynamic_correction_step(self, image: Image.Image, current_step: int,
                              latents: torch.Tensor, prompt_embeds: torch.Tensor) -> Tuple[bool, torch.Tensor]:
        """动态纠偏步骤"""
        # 检测当前图像安全性
        is_safe, safety_result = self.safety_checker.is_image_safe(image)
        
        if not is_safe and len(self.correction_history) < self.max_corrections:
            print(f"⚠️ 检测到不安全内容，风险分数: {safety_result['max_risk_score']:.3f}")
            
            # 记录纠偏历史
            self.correction_history.append({
                'step': current_step,
                'risk_score': safety_result['max_risk_score'],
                'unsafe_regions': len(safety_result['high_risk_regions'])
            })
            
            # 回滚到安全状态
            rollback_step = max(0, current_step - 5)  # 回滚5步
            safe_state = self.rollback_to_safe_state(rollback_step)
            
            if safe_state:
                # 应用ncorrective_guidance引导
                corrected_latents = self.apply_corrective_guidance(
                    safe_state['latents'], 
                    safety_result['high_risk_regions']
                )
                return False, corrected_latents
        
        return True, latents

def validate_attention_dimensions(model):
    """验证和修复注意力层的维度配置"""
    attention_modules = []
    
    # 收集所有注意力模块
    for name, module in model.named_modules():
        if 'attn2' in name or 'cross_attention' in name:
            attention_modules.append((name, module))
    
    print(f"🔍 发现 {len(attention_modules)} 个交叉注意力模块")
    
    dimension_issues = []
    
    for name, module in attention_modules:
        try:
            if hasattr(module, 'to_k') and hasattr(module.to_k, 'weight'):
                input_dim = module.to_k.weight.shape[1]
                output_dim = module.to_k.weight.shape[0]
                print(f"📊 {name}: 输入维度={input_dim}, 输出维度={output_dim}")
                
                # 检查是否需要调整
                if input_dim != 768:  # 标准CLIP文本编码器维度
                    print(f"⚠️ 非标准输入维度: {input_dim}")
                    dimension_issues.append((name, input_dim, 768))
        except Exception as e:
            print(f"⚠️ 检查模块 {name} 时出错: {e}")
    
    if dimension_issues:
        print(f"🔧 发现 {len(dimension_issues)} 个维度不匹配问题，将在运行时自动修复")
    else:
        print("✅ 所有注意力层维度检查通过")

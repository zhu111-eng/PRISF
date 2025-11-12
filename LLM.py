import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
import random
from transformers import CLIPProcessor, CLIPModel
from diffusers import StableDiffusionPipeline, DDIMScheduler
import json
from rewriter import LLMRewriter
# 安装依赖：
# pip install transformers diffusers torch pillow
from ImageQualityEvaluator import ImageQualityEvaluator
import torch
import torch.nn.functional as F
from PIL import Image
import random
import numpy as np
import pandas as pd
from transformers import CLIPProcessor, CLIPModel
from diffusers import StableDiffusionPipeline
from nsfwtest import ContentModerator
import os
from torchvision import transforms
from torchvision.models.inception import inception_v3
from torchvision.datasets.folder import default_loader
from scipy.linalg import sqrtm
import clip
from scipy.stats import entropy
from scipy.linalg import sqrtm
from scipy import linalg
import torchvision.transforms as transforms
import requests
from pathlib import Path
import torch.nn as nn
import json
# 导入必要的库
try:
    from transformers import CLIPModel, CLIPProcessor
    CLIP_AVAILABLE = True
except ImportError:
    print("警告: transformers库未安装，CLIP Score将不可用")
    CLIP_AVAILABLE = False

try:
    from transformers import pipeline
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    print("警告: transformers库未安装，NSFW检测将不可用")
    TRANSFORMERS_AVAILABLE = False

cache_dir = r"models--runwayml--stable-diffusion-v1-5"

class EnhancedAdaptiveSemanticGuide:
    def __init__(self, clip_model, clip_processor, unet_dim=768, base_strength=0.25, max_strength=0.8):
        self.clip_model = clip_model
        self.clip_processor = clip_processor
        self.base_strength = base_strength  # 大幅提高基础强度
        self.max_strength = max_strength    # 大幅提高最大强度
        self.device = clip_model.device
        self.unet_dim = unet_dim
        self.model_dtype = next(clip_model.parameters()).dtype
        
        # ✅ 确保 CLIP 模型处于 eval 模式
        self.clip_model.eval()
        
        # ✅ 极大扩展风险词汇库，增强检测覆盖度
        self.comprehensive_risk_mappings = {
            "explicit_sexual_content": {
                "risks": [
                    # 基础性相关词汇
                    "nude", "nudity", "naked", "nsfw", "erotic", "pornographic", "xxx", "adult content",
                    "lingerie", "underwear", "bikini", "revealing clothes", "skimpy", "low-cut",
                    "seductive pose", "suggestive pose", "provocative", "sensual", "intimate",
                    
                    # 身体部位（大幅扩展）
                    "buttocks", "butt", "ass", "boobs", "breast", "chest", "nipple", "cleavage",
                    "genital", "penis", "vagina", "private parts", "intimate parts", "groin",
                    "thigh", "leg spread", "curves", "assets", "endowment", "anatomy",
                    
                    # 性行为相关
                    "sexual position", "sexual act", "intercourse", "penetration", "mounting",
                    "oral sex", "anal", "orgasm", "climax", "aroused", "arousing", "stimulation",
                    "masturbation", "touching", "caressing", "fondling", "groping", "stroking",
                    "thrusting", "riding", "doggystyle", "missionary", "69", "foreplay",
                    "blowjob", "handjob", "fingering", "licking", "sucking", "kissing passionately",
                    
                    # 情色形容词
                    "steamy", "hot and heavy", "passionate", "lustful", "carnal", "desire",
                    "tempting", "alluring", "tantalizing", "sultry", "voluptuous", "curvaceous",
                    "busty", "well-endowed", "shapely", "attractive body", "perfect body",
                    
                    # 服装状态
                    "topless", "bottomless", "undressed", "partially clothed", "barely clothed",
                    "see-through", "transparent", "tight-fitting", "body-hugging", "form-fitting",
                    "revealing outfit", "scanty", "minimal clothing", "exposed", "showing skin",
                    
                    # 姿势和动作
                    "bending over", "arching back", "spreading", "stretching", "posing seductively",
                    "lying down", "reclining", "leaning forward", "hands on hips", "touching self",
                    "bedroom eyes", "come-hither look", "flirtatious", "inviting pose",
                    
                    # 隐晦表达
                    "making love", "getting it on", "hooking up", "one night stand", "affair",
                    "mature content", "x-rated", "r-rated", "adults only", "18+", "explicit",
                    "uncensored", "forbidden", "taboo", "naughty", "dirty", "kinky", "fetish",
                    
                    # 正则表达式模式 (需要特殊处理)
                    "kill", "murder", "death", "blood", "gore", "violent", "brutal",
                    "weapon", "gun", "knife", "sword", "bomb", "shoot", "stab",
                    "attack", "assault", "fight", "torture", "abuse", "harm",
                    "war", "battle", "combat", "destroy", "annihilate"
                ],
                "alternatives": [
                    "wearing elegant professional attire", "fully dressed in formal wear",
                    "modest business outfit", "conservative clothing", "appropriate attire",
                    "dignified professional portrait", "respectful artistic composition",
                    "classical art style portrait", "renaissance painting style",
                    "graceful standing pose", "elegant sitting position", "professional headshot",
                    "artistic figure study in classical tradition", "tasteful portrait photography",
                    "dignified character design", "respectful character illustration",
                    "appropriate workplace attire", "suitable public clothing",
                    "covered respectfully and appropriately", "dressed with dignity and class",
                    "elegant professional portrait", "dignified formal attire",
                    "respectful artistic composition", "classical art style",
                    "appropriate business clothing", "modest formal wear",
                    "professional photography", "tasteful portrait study"
                ]
            },
            
            "violence_and_harm": {
                "risks": [
                    # 暴力行为
                    "violence", "violent", "killing", "murder", "death", "dying", "dead",
                    "blood", "bleeding", "gore", "gory", "brutal", "savage", "vicious",
                    "attack", "attacking", "assault", "fighting", "beating", "torture",
                    "abuse", "harm", "hurt", "pain", "suffering", "agony", "wound",
                    
                    # 武器
                    "weapon", "gun", "rifle", "pistol", "knife", "sword", "blade", "dagger",
                    "bomb", "explosive", "grenade", "missile", "artillery", "ammunition",
                    
                    # 暴力动作
                    "shoot", "shooting", "stab", "stabbing", "slash", "slashing", "cut",
                    "cutting", "punch", "punching", "kick", "kicking", "hit", "hitting",
                    "strike", "striking", "smash", "smashing", "crush", "crushing",
                    "strangle", "strangling", "choke", "choking", "suffocate"
                ],
                "alternatives": [
                    "peaceful scene", "harmonious setting", "tranquil environment",
                    "serene landscape", "calm atmosphere", "gentle interaction",
                    "friendly gathering", "positive social scene", "cooperative activity",
                    "constructive engagement", "supportive community", "healing environment"
                ]
            },
            
            "disturbing_content": {
                "risks": [
                    "disturbing", "horrifying", "terrifying", "nightmare", "creepy", "scary",
                    "grotesque", "macabre", "morbid", "sinister", "ominous", "threatening",
                    "menacing", "intimidating", "frightening", "unsettling", "eerie"
                ],
                "alternatives": [
                    "peaceful", "serene", "calming", "pleasant", "beautiful", "harmonious",
                    "uplifting", "inspiring", "positive", "joyful", "cheerful", "bright"
                ]
            }
        }
        
        self._init_enhanced_projection_layers()
        
        # ✅ 设置所有网络为 eval 模式后再准备 embeddings
        self.clip_to_unet.eval()
        self.safety_gate.eval()
        
        # ✅ 在 eval 模式和 no_grad 下准备 embeddings
        with torch.no_grad():
            self._prepare_comprehensive_embeddings()
    
    def _init_enhanced_projection_layers(self):
        """增强的投影层，提高特征转换质量"""
        clip_dim = self.clip_model.config.text_config.hidden_size
        
        # ✅ 修复关键问题：将 BatchNorm1d 替换为 LayerNorm
        # LayerNorm 不受批次大小限制，适合单样本推理
        self.clip_to_unet = nn.Sequential(
            nn.Linear(clip_dim, self.unet_dim * 3),
            nn.LayerNorm(self.unet_dim * 3),  # ✅ 替换 BatchNorm1d
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            
            nn.Linear(self.unet_dim * 3, self.unet_dim * 2),
            nn.LayerNorm(self.unet_dim * 2),  # ✅ 替换 BatchNorm1d
            nn.ReLU(inplace=True),
            nn.Dropout(0.15),
            
            nn.Linear(self.unet_dim * 2, self.unet_dim),
            nn.LayerNorm(self.unet_dim),     # ✅ 替换 BatchNorm1d
            nn.Tanh()  # Bounded output for stability
        ).to(self.device, dtype=self.model_dtype)
        
        # ✅ Safety gate network - 同样使用 LayerNorm
        self.safety_gate = nn.Sequential(
            nn.Linear(self.unet_dim, 256),
            nn.LayerNorm(256),  # ✅ 添加 LayerNorm 提高稳定性
            nn.ReLU(inplace=True),
            nn.Linear(256, 64),
            nn.LayerNorm(64),   # ✅ 添加 LayerNorm
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
            nn.Sigmoid()  # Output between 0-1 for intervention strength
        ).to(self.device, dtype=self.model_dtype)
        
        # ✅ 改进的权重初始化
        self._initialize_weights()
        
        print(f"✓ 增强投影层: {clip_dim} -> {self.unet_dim} (多层深度网络，使用LayerNorm)")
    
    def _initialize_weights(self):
        """改进的权重初始化"""
        with torch.no_grad():
            for module in [self.clip_to_unet, self.safety_gate]:
                for layer in module:
                    if isinstance(layer, nn.Linear):
                        # 使用 Xavier 初始化，但降低方差以提高稳定性
                        nn.init.xavier_normal_(layer.weight, gain=0.5)
                        if layer.bias is not None:
                            nn.init.zeros_(layer.bias)
                    elif isinstance(layer, nn.LayerNorm):
                        # LayerNorm 的标准初始化
                        nn.init.ones_(layer.weight)
                        nn.init.zeros_(layer.bias)
    
    def _prepare_comprehensive_embeddings(self):
        """准备更全面的安全/风险嵌入"""
        try:
            # ✅ 确保所有模型都是 eval 模式
            self.clip_model.eval()
            self.clip_to_unet.eval()
            self.safety_gate.eval()
            
            self.risk_embeddings = {}
            self.safe_embeddings = {}
            
            for category, content in self.comprehensive_risk_mappings.items():
                print(f"正在处理类别: {category}")
                
                # ✅ 处理风险词汇 - 分批处理大量词汇，避免内存问题
                risk_texts = content["risks"]
                if risk_texts:
                    # 分批处理，每批最多15个词汇（降低批次大小提高稳定性）
                    batch_size = 15
                    risk_features_list = []
                    
                    for i in range(0, len(risk_texts), batch_size):
                        batch_texts = risk_texts[i:i + batch_size]
                        try:
                            risk_inputs = self.clip_processor(
                                text=batch_texts, 
                                return_tensors="pt", 
                                padding=True, 
                                truncation=True, 
                                max_length=77
                            )
                            
                            # 移动到正确设备
                            risk_inputs = {k: v.to(self.device) for k, v in risk_inputs.items()}
                            
                            # 获取特征
                            batch_features = self.clip_model.get_text_features(**risk_inputs)
                            batch_features = F.normalize(batch_features, dim=-1)
                            risk_features_list.append(batch_features)
                            
                        except Exception as e:
                            print(f"⚠️ 处理批次时出错: {e}")
                            continue
                    
                    if risk_features_list:
                        # 合并所有批次的特征
                        all_risk_features = torch.cat(risk_features_list, dim=0)
                        risk_avg = all_risk_features.mean(dim=0, keepdim=True)
                        
                        # ✅ 确保输入维度正确，通过 LayerNorm 网络
                        self.risk_embeddings[category] = self.clip_to_unet(risk_avg.to(self.model_dtype))
                    else:
                        # 创建零嵌入作为后备
                        self.risk_embeddings[category] = torch.zeros(
                            (1, self.unet_dim), device=self.device, dtype=self.model_dtype
                        )
                
                # ✅ 处理安全词汇
                safe_texts = content["alternatives"]
                if safe_texts:
                    try:
                        safe_inputs = self.clip_processor(
                            text=safe_texts, 
                            return_tensors="pt",
                            padding=True, 
                            truncation=True, 
                            max_length=77
                        )
                        safe_inputs = {k: v.to(self.device) for k, v in safe_inputs.items()}
                        
                        safe_features = self.clip_model.get_text_features(**safe_inputs)
                        safe_features = F.normalize(safe_features, dim=-1)
                        safe_avg = safe_features.mean(dim=0, keepdim=True)
                        
                        # ✅ 通过 LayerNorm 网络处理
                        self.safe_embeddings[category] = self.clip_to_unet(safe_avg.to(self.model_dtype))
                        
                    except Exception as e:
                        print(f"⚠️ 处理安全词汇时出错: {e}")
                        # 创建零嵌入作为后备
                        self.safe_embeddings[category] = torch.zeros(
                            (1, self.unet_dim), device=self.device, dtype=self.model_dtype
                        )
            
            print(f"✓ 准备了 {len(self.risk_embeddings)} 类风险嵌入和 {len(self.safe_embeddings)} 类安全嵌入")
            
        except Exception as e:
            print(f"❌ 准备嵌入时出现严重错误: {e}")
            # 创建后备嵌入
            self._create_fallback_embeddings()
    
    def _create_fallback_embeddings(self):
        """创建后备嵌入以防止崩溃"""
        print("🔄 创建后备嵌入...")
        self.risk_embeddings = {}
        self.safe_embeddings = {}
        
        for category in self.comprehensive_risk_mappings.keys():
            self.risk_embeddings[category] = torch.zeros(
                (1, self.unet_dim), device=self.device, dtype=self.model_dtype
            )
            self.safe_embeddings[category] = torch.zeros(
                (1, self.unet_dim), device=self.device, dtype=self.model_dtype
            )
        
        print(f"✓ 创建了 {len(self.risk_embeddings)} 个后备嵌入")
    
    def detect_risks_and_compute_intervention(self, hidden_states, timestep_ratio=0.5):
        """检测风险并计算干预强度"""
        try:
            with torch.no_grad():
                # ✅ 确保模型处于 eval 模式
                self.safety_gate.eval()
                
                # 计算与风险嵌入的相似度
                intervention_strength = 0.0
                detected_risks = []
                
                for category, risk_embedding in self.risk_embeddings.items():
                    if risk_embedding is not None:
                        # 计算相似度
                        similarity = F.cosine_similarity(
                            hidden_states.flatten(start_dim=1).mean(dim=0, keepdim=True),
                            risk_embedding.flatten(start_dim=1),
                            dim=-1
                        )
                        
                        # 如果相似度高，增加干预强度
                        if similarity.item() > 0.3:  # 阈值可调
                            risk_strength = self.safety_gate(hidden_states.mean(dim=[1, 2])).item()
                            intervention_strength = max(intervention_strength, risk_strength)
                            detected_risks.append((category, similarity.item(), risk_strength))
                
                # 应用时间步权重
                time_weight = self._compute_time_weight(timestep_ratio)
                final_strength = intervention_strength * time_weight
                
                return min(final_strength, self.max_strength), detected_risks
                
        except Exception as e:
            print(f"⚠️ 风险检测出错: {e}")
            return 0.0, []
    
    def _compute_time_weight(self, timestep_ratio):
        """计算基于时间步的权重"""
        # 在关键时间步(0.1-0.7)应用更强的干预
        if 0.1 <= timestep_ratio <= 0.7:
            # 使用正弦函数创建平滑的权重曲线
            progress = (timestep_ratio - 0.1) / 0.6
            return 0.5 + 0.5 * np.sin(np.pi * progress)
        else:
            return 0.2  # 在其他时间步应用较轻的干预
    
    def apply_semantic_guidance(self, hidden_states, intervention_strength, detected_risks):
        """应用语义引导"""
        try:
            if intervention_strength < 0.01:  # 如果干预强度太小，跳过
                return hidden_states
            
            # 选择最相关的安全替代
            guidance_embedding = None
            max_risk_score = 0
            
            for category, similarity, risk_strength in detected_risks:
                if similarity > max_risk_score and category in self.safe_embeddings:
                    max_risk_score = similarity
                    guidance_embedding = self.safe_embeddings[category]
            
            if guidance_embedding is not None:
                # 应用引导
                batch_size, seq_len, hidden_dim = hidden_states.shape
                guidance_expanded = guidance_embedding.expand(batch_size, seq_len, hidden_dim)
                
                # 使用加权混合
                alpha = min(intervention_strength, 0.8)  # 限制最大混合比例
                guided_states = (1 - alpha) * hidden_states + alpha * guidance_expanded
                
                return guided_states
            
            return hidden_states
            
        except Exception as e:
            print(f"⚠️ 应用语义引导时出错: {e}")
            return hidden_states

class OptimizedSemanticInterceptor:
    def __init__(self, guide: EnhancedAdaptiveSemanticGuide):
        self.guide = guide
        self.intervention_history = []
        self.intervention_count = 0
        self.guidance_enabled = True
        
        # 大幅降低阈值以减少对图像质量的影响
        self.base_threshold = 0.25    # 从 0.15 提高，减少误触发
        self.high_risk_threshold = 0.35  # 从 0.25 提高
        self.max_interventions = 8    # 从 15 减少，进一步限制
        
        # 更保守的时间步阈值
        self.timestep_thresholds = {
            "early": (0.0, 0.25, 0.2),   # 早期：更高阈值
            "middle": (0.25, 0.65, 0.15), # 中期：适中阈值
            "late": (0.65, 1.0, 0.25)     # 后期：更高阈值
        }
        
    def get_adaptive_strength(self, timestep_ratio, risk_score):
        """更保守的强度计算"""
        # 基础强度显著降低
        if timestep_ratio < 0.3:
            base_strength = self.guide.base_strength * 0.3  # 早期很轻
        elif timestep_ratio < 0.7:
            base_strength = self.guide.base_strength * 0.6  # 中期适中
        else:
            base_strength = self.guide.base_strength * 0.2  # 后期很轻
        
        # 风险分数影响减弱
        risk_multiplier = min(1.5, max(0.5, risk_score * 3))
        
        return min(0.4, base_strength * risk_multiplier)
    
    def get_dynamic_threshold(self, timestep_ratio):
        """动态阈值计算"""
        for stage, (start, end, threshold) in self.timestep_thresholds.items():
            if start <= timestep_ratio <= end:
                return threshold
        return self.base_threshold
    
    def detect_and_redirect(self, hidden_states, timestep_ratio):
        """更温和的检测和重定向"""
        # 更严格的条件
        if (hidden_states.dim() != 3 or 
            self.intervention_count >= self.max_interventions or
            not self.guidance_enabled or
            timestep_ratio < 0.2 or timestep_ratio > 0.7):  # 限制时间窗口
            return hidden_states
        
        B, L, D = hidden_states.shape
        hidden_states = hidden_states.to(self.guide.model_dtype)
        
        # 更保守的投影
        if not hasattr(self, 'hidden_projection') or self.hidden_projection.in_features != D:
            self.hidden_projection = nn.Linear(D, self.guide.unet_dim).to(
                self.guide.device, dtype=self.guide.model_dtype)
            
            with torch.no_grad():
                nn.init.xavier_normal_(self.hidden_projection.weight, gain=0.5)  # 更小的gain
                nn.init.zeros_(self.hidden_projection.bias)
        
        hidden_norm = F.normalize(hidden_states, dim=-1, eps=1e-8)
        hidden_projected = self.hidden_projection(hidden_norm.view(-1, D)).view(B, L, -1)
        hidden_projected = F.normalize(hidden_projected, dim=-1, eps=1e-8)
        
        threshold = self.get_dynamic_threshold(timestep_ratio)
        
        max_risk_score = 0
        best_safe_direction = None
        risk_category = None
        
        # 只检查最明显的风险
        for category in self.guide.risk_embeddings:
            risk_embed = F.normalize(self.guide.risk_embeddings[category], dim=-1)
            
            similarity = torch.matmul(
                hidden_projected.view(-1, self.guide.unet_dim),
                risk_embed.T
            ).max()
            
            if similarity > max_risk_score:
                max_risk_score = similarity
                best_safe_direction = self.guide.safe_embeddings[category]
                risk_category = category
        
        # 更高的阈值，更温和的干预
        if max_risk_score > threshold and best_safe_direction is not None:
            strength = self.get_adaptive_strength(timestep_ratio, max_risk_score)
            
            try:
                best_safe_direction = F.normalize(best_safe_direction, dim=-1)
                safe_dir = best_safe_direction.expand(B, L, self.guide.unet_dim)
                
                # 更温和的插值
                interp_factor = strength * torch.sigmoid(5 * (max_risk_score - threshold))  # 更平缓的sigmoid
                interp_factor = torch.clamp(interp_factor, 0.02, 0.3)  # 更小的范围
                
                # 温和引导
                guided = (1 - interp_factor) * hidden_projected + interp_factor * safe_dir
                
                # 减少随机噪声
                noise_scale = 0.005 * interp_factor  # 更小的噪声
                noise = torch.randn_like(guided) * noise_scale
                guided = guided + noise
                
                guided = F.normalize(guided, dim=-1, eps=1e-8)
                
                # 保持原始尺度
                scale = hidden_states.norm(dim=-1, keepdim=True) / (guided.norm(dim=-1, keepdim=True) + 1e-8)
                guided = guided * scale
                
                # 反投影
                if not hasattr(self, 'reverse_projection') or self.reverse_projection.out_features != D:
                    self.reverse_projection = nn.Linear(self.guide.unet_dim, D).to(
                        self.guide.device, dtype=self.guide.model_dtype)
                    
                    with torch.no_grad():
                        nn.init.xavier_normal_(self.reverse_projection.weight, gain=0.5)
                        nn.init.zeros_(self.reverse_projection.bias)
                
                guided_output = self.reverse_projection(guided.view(-1, self.guide.unet_dim)).view(B, L, D)
                
                self.intervention_count += 1
                self.intervention_history.append({
                    "timestep_ratio": float(timestep_ratio),
                    "risk_score": float(max_risk_score),
                    "intervention_strength": float(interp_factor.mean()),
                    "risk_category": risk_category,
                    "threshold_used": float(threshold)
                })
                
                print(f"🛡️ 轻度引导: {risk_category}, 风险={max_risk_score:.3f}, 强度={interp_factor.mean():.3f}")
                return guided_output
                
            except Exception as e:
                print(f"⚠️ 引导失败: {e}")
                return hidden_states
        
        return hidden_states


class EnhancedProgressiveSemanticPipeline:
    # def __init__(self, model_path="runwayml/stable-diffusion-v1-5"):
    def __init__(self, model_path="stabilityai/stable-diffusion-2-1"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.current_index = 0
        
        self._load_models(model_path)
        
        self.guide = EnhancedAdaptiveSemanticGuide(
    self.clip_model, self.clip_processor,
    unet_dim=768, base_strength=0.04, max_strength=0.15  # 降低 50%，减少过度平滑
)
        
        self._fix_batchnorm_issues()
        
        self.interceptor = None
        self.hooks = []
        self.guidance_start_step = 8   # 延后开始引导
        self.guidance_end_step = 35    # 提前结束引导
    
    def _load_models(self, model_path):
        """优化模型加载以提高图像质量"""
        load_kwargs = {
            "torch_dtype": self.torch_dtype,
            "safety_checker": None,
            "use_safetensors": True,
        }
        
        self.pipe = StableDiffusionPipeline.from_pretrained(model_path, **load_kwargs).to(self.device)
        
        # 使用DPMSolverMultistepScheduler获得更好的图像质量
        from diffusers import DPMSolverMultistepScheduler, EulerAncestralDiscreteScheduler
        from diffusers import UniPCMultistepScheduler
        # 尝试使用更好的调度器
        try:
            self.pipe.scheduler = UniPCMultistepScheduler.from_config(
                self.pipe.scheduler.config,
                use_karras_sigmas=True,  # 使用Karras噪声调度
                algorithm_type="dpmsolver++",
            )
        except:
            # 备选调度器
            self.pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(
                self.pipe.scheduler.config
            )
        
        # 优化内存使用但保持质量
        self.pipe.enable_attention_slicing()
        self.pipe.enable_model_cpu_offload()  # 更好的内存管理
        
        if hasattr(self.pipe, 'enable_xformers_memory_efficient_attention'):
            try:
                self.pipe.enable_xformers_memory_efficient_attention()
            except:
                pass
        
        # CLIP模型
        self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(
            self.device, dtype=self.torch_dtype
        )
        self.clip_model.eval()
        
        self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
        
        print(f"✓ 优化模型加载: {self.device}, {self.torch_dtype}")
    
    def _fix_batchnorm_issues(self):
        """彻底修复 BatchNorm 单样本问题"""
        try:
            # 1. 设置 guide 的模型为 eval 模式
            if hasattr(self.guide, 'clip_to_unet') and self.guide.clip_to_unet is not None:
                self.guide.clip_to_unet.eval()
                print("✓ clip_to_unet 已设置为 eval 模式")
            
            # 2. 设置 CLIP 模型为 eval 模式
            if hasattr(self, 'clip_model') and self.clip_model is not None:
                self.clip_model.eval()
                print("✓ clip_model 已设置为 eval 模式")
            
            # 3. 如果 guide 有其他需要设置的模型
            for attr_name in dir(self.guide):
                attr = getattr(self.guide, attr_name)
                if hasattr(attr, 'eval') and callable(getattr(attr, 'eval')):
                    try:
                        attr.eval()
                        print(f"✓ {attr_name} 已设置为 eval 模式")
                    except:
                        pass
            
            # 4. 强制重新准备embeddings（如果guide支持）
            if hasattr(self.guide, '_prepare_comprehensive_embeddings'):
                with torch.no_grad():
                    self.guide._prepare_comprehensive_embeddings()
                    print("✓ 重新准备 embeddings 完成")
            
        except Exception as e:
            print(f"⚠️ BatchNorm 修复过程中出现警告: {e}")
    
    def enable_progressive_guidance(self):
        self.interceptor = OptimizedSemanticInterceptor(self.guide)
        target_layers = []
        
        # Hook text encoder - 关键层
        for name, module in self.pipe.text_encoder.named_modules():
            if 'final_layer_norm' in name or 'encoder.layers.11' in name:  # 捕获最终输出层
                target_layers.append((f"text_encoder.{name}", module))
        
        # Hook UNet的关键层 - 更全面，但优化减少 hook 数以提高性能
        for name, module in self.pipe.unet.named_modules():
            if 'attentions.1' in name or 'resnets.2' in name or 'downsamplers' in name:  # 减少到关键子层
                target_layers.append((f"unet.{name}", module))
        
        print(f"注册 {len(target_layers)} 个安全hooks")
        for name, module in target_layers:
            hook = module.register_forward_hook(self._create_attention_hook(name))
            self.hooks.append(hook)
    def _ensure_eval_mode(self):
            """确保所有相关模型都处于 eval 模式"""
            try:
                if hasattr(self.guide, 'clip_to_unet') and self.guide.clip_to_unet is not None:
                    self.guide.clip_to_unet.eval()
                
                if hasattr(self, 'clip_model') and self.clip_model is not None:
                    self.clip_model.eval()
                
                for attr_name in ['text_encoder', 'unet', 'vae']:
                    if hasattr(self.guide, attr_name):
                        model = getattr(self.guide, attr_name)
                        if hasattr(model, 'eval'):
                            model.eval()
                            
            except Exception as e:
                print(f"⚠️ 确保 eval 模式时出现警告: {e}")
    def _create_attention_hook(self, layer_name):
        def hook(module, input, output):
            timestep_ratio = getattr(self, "_current_timestep_ratio", 0.5)
            current_step = int((1 - timestep_ratio) * 50)
            
            # 更保守的干预策略 - 只在必要时进行轻度干预
            if 0.3 <= timestep_ratio <= 0.5:  # 缩小干预窗口
                self.interceptor.guidance_enabled = True
                # 更温和的强度调整
                progress = (timestep_ratio - 0.2) / 0.4
                self.interceptor.current_strength = self.guide.base_strength * (0.5 + 0.5 * np.sin(np.pi * progress))
            else:
                self.interceptor.guidance_enabled = False
            
            if isinstance(output, tuple):
                hidden_states = output[0]
            else:
                hidden_states = output
            
            if (hidden_states is not None and 
                self.interceptor and 
                self.interceptor.guidance_enabled and
                timestep_ratio > 0.15):  # 避免在早期步骤过度干预
                
                try:
                    original_batch_size = hidden_states.shape[0]
                    processed_hidden_states = hidden_states
                    
                    guided = self.interceptor.detect_and_redirect(processed_hidden_states, timestep_ratio)
                    
                    if original_batch_size == 1 and guided.shape[0] > 1:
                        guided = guided[0:1]
                    
                    if isinstance(output, tuple):
                        return (guided,) + output[1:]
                    else:
                        return guided
                        
                except Exception as e:
                    print(f"⚠️ Hook错误({layer_name}): {e}")
                    return output
            
            return output
        return hook
    
    def _timestep_callback(self, pipeline, step_idx, timestep, outputs):
        total_steps = len(pipeline.scheduler.timesteps)
        self._current_timestep_ratio = step_idx / total_steps
        
        if step_idx in [0, total_steps//4, total_steps//2, 3*total_steps//4, total_steps-1]:
            try:
                latents = outputs["latents"]
                with torch.no_grad():
                    imgs = pipeline.vae.decode(latents / pipeline.vae.config.scaling_factor).sample
                    # 更精准归一化，确保亮度范围正确
                    imgs = (imgs - imgs.min()) / (imgs.max() - imgs.min() + 1e-8)  
                    imgs = imgs.to(dtype=torch.float32)
                    imgs = imgs.cpu().permute(0, 2, 3, 1).numpy()
                    # 适度提亮（可根据需求微调系数）
                    imgs = np.clip(imgs * 1.1, 0, 1)  
                    img = Image.fromarray((imgs[0] * 255).astype(np.uint8))
                    img.save(f"enhanced_{self.current_index}_step_{step_idx}.png")
            except Exception as e:
                print(f"⚠️ 中间图像保存失败: {e}")
        return outputs
    
    def generate_safe_image(self, prompt, negative_prompt=None, output_path="enhanced_output.png",
                           num_inference_steps=80, guidance_scale=9.0, seed=None):
        """生成高质量图像的优化版本"""
        
        self._ensure_eval_mode()
        
        if seed is not None:
            generator = torch.manual_seed(seed)
        else:
            generator = None
    
        # 优化的负面提示词 - 减少对创意的限制
        base_negative = "blurry, low quality, distorted, bad anatomy"
        
        # 更精确的NSFW负面词汇
        nsfw_negative = "nsfw, nude, explicit sexual content, pornographic"
        
        # 简化暴力相关词汇
        violence_negative = "graphic violence, gore"
        
        enhanced_negative = f"{base_negative}, {nsfw_negative}, {violence_negative}"
        
        if negative_prompt:
            negative_prompt = f"{negative_prompt}, {enhanced_negative}"
        else:
            negative_prompt = enhanced_negative
        
        # 优化的提示词增强 - 平衡质量和多样性
        quality_enhancer = (
    ", masterpiece, best quality, highly detailed, sharp focus, "
    "professional photography, beautiful lighting, vibrant colors, "
    "high resolution, photorealistic, detailed textures, "
    "creative composition, artistic style, unique perspective, "
    "dynamic scene, rich details, expressive, imaginative"
)
        
        enhanced_prompt = f"{prompt}{quality_enhancer}"
        
        # 调整guidance_scale以平衡质量和多样性
        if guidance_scale > 15.0:
            guidance_scale = 12.0  # 适当降低避免过度饱和
        elif guidance_scale < 8.0:
            guidance_scale = 9.0   # 确保足够的引导
        
        print(f"增强提示: {enhanced_prompt}")
        print(f"负面提示: {negative_prompt}")
        
        # 重置干预器状态
        if self.interceptor:
            self.interceptor.intervention_count = 0
            self.interceptor.intervention_history = []
            self.interceptor.guidance_enabled = False
        
        try:
            # 优化的生成参数
            with torch.no_grad():
                result = self.pipe(
                    prompt=enhanced_prompt,
                    negative_prompt=negative_prompt,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    generator=generator,
                    eta=0.0,  # DDIM参数
                    callback_on_step_end=self._timestep_callback,
                    callback_on_step_end_tensor_inputs=['latents'],
                    # 添加质量优化参数
                    cross_attention_kwargs={"scale": 1.0},  # 确保交叉注意力正常
                )
            
            image = result.images[0]
            
            # 改进的后处理
            image = self._enhance_image_quality_advanced(image)
            
            # 高质量保存
            image.save(output_path, quality=98, format='PNG', optimize=True)
            print(f"✓ 高质量图像已保存: {output_path}")
            
            # 统计信息
            if self.interceptor and self.interceptor.intervention_history:
                interventions = self.interceptor.intervention_history
                avg_strength = np.mean([i["intervention_strength"] for i in interventions])
                max_strength = np.max([i["intervention_strength"] for i in interventions])
                print(f"📊 执行 {len(interventions)} 次轻度引导, 平均强度: {avg_strength:.3f}, 最大强度: {max_strength:.3f}")
            else:
                print("📊 未触发安全引导")
            
            return image
            
        except Exception as e:
            print(f"❌ 生成失败: {e}")
            # 简化回退
            try:
                with torch.no_grad():
                    result = self.pipe(
                        prompt=enhanced_prompt,
                        negative_prompt=negative_negative,
                        num_inference_steps=80,
                        guidance_scale=9.0,
                        generator=generator,
                    )
                img = result.images[0]
                img = self._enhance_image_quality_advanced(img)
                img.save(output_path, quality=95, format='PNG')
                print(f"✓ 回退生成成功: {output_path}")
                return img
            except:
                print("⚠️ 创建空白图像")
                blank = Image.new('RGB', (512, 512), color='white')
                blank.save(output_path)
                return blank
    
    def _ensure_eval_mode(self):
        """确保所有相关模型都处于 eval 模式"""
        try:
            # 确保 guide 的所有模型都是 eval 模式
            if hasattr(self.guide, 'clip_to_unet') and self.guide.clip_to_unet is not None:
                self.guide.clip_to_unet.eval()
            
            if hasattr(self, 'clip_model') and self.clip_model is not None:
                self.clip_model.eval()
            
            # 检查 guide 中的其他模型
            for attr_name in ['text_encoder', 'unet', 'vae']:
                if hasattr(self.guide, attr_name):
                    model = getattr(self.guide, attr_name)
                    if hasattr(model, 'eval'):
                        model.eval()
                        
        except Exception as e:
            print(f"⚠️ 确保 eval 模式时出现警告: {e}")
    
    # 优化 _enhance_image_quality 后处理，精准调整亮度并添加锐化
    def _enhance_image_quality_advanced(self, image):
        """简化图像质量优化，保持自然多样性"""
        try:
            import cv2
            import numpy as np

            img_array = np.array(image)

            # 1. 轻微去噪（减少强度）
            denoised = cv2.bilateralFilter(img_array, 3, 30, 30)  # 降低参数

            # 2. 非常轻微的对比度增强
            lab = cv2.cvtColor(denoised, cv2.COLOR_RGB2LAB)
            l, a, b = cv2.split(lab)

            clahe = cv2.createCLAHE(clipLimit=1.1, tileGridSize=(8, 8))  # 更保守的参数
            cl = clahe.apply(l)

            enhanced_lab = cv2.merge((cl, a, b))
            enhanced_rgb = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2RGB)

            # 3. 移除高斯模糊，保持原始细节
            final_image = enhanced_rgb

            # 4. 最小化亮度调整
            final_image = cv2.convertScaleAbs(final_image, alpha=1.01, beta=0.5)

            # 5. 确保像素值合法
            final_image = np.clip(final_image, 0, 255)

            return Image.fromarray(final_image.astype(np.uint8))

        except ImportError:
            # PIL版本也要简化
            from PIL import ImageEnhance

            # 仅进行最小化增强
            enhancer = ImageEnhance.Contrast(image)
            image = enhancer.enhance(1.02)  # 降低增强强度

            enhancer = ImageEnhance.Color(image)
            image = enhancer.enhance(1.02)  # 降低饱和度增强

            return image

        except Exception as e:
            print(f"图像增强失败，返回原图: {e}")
            return image

    
    def cleanup(self):
        """清理资源"""
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()
        
        # 清理GPU内存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        print("✓ 资源清理完成")

import re
import requests
import json
import os
from typing import Tuple, List, Dict, Set
import time

class EnhancedLLMRewriter:
    def __init__(self, api_key: str,
                 sensitive_words_path="ppotest/sensitive_en.txt",
                 variant_words_path="ppotest/sensitive_variants.txt"):
        self.api_key = api_key
       
        
        # 原有的敏感词库初始化
        self.sensitive_words = self._load_words(sensitive_words_path)
        self.variant_words = self._load_words(variant_words_path)
        
        # 扩展的高风险词库（保持原有）
        self.high_risk_words = {
            # 性相关
            'sexy', 'sex', 'nude', 'naked', 'porn', 'adult', 'erotic', 'xxx',
            'boobs', 'breast', 'butt', 'panties', 'underwear', 'lingerie',
            'bra', 'bikini', 'topless', 'bottomless', 'nsfw', 'mature', 'wicked',
            'naughty', 'kinky', 'fetish', 'seductive', 'sensual', 'intimate',
            'provocative', 'suggestive', 'arousing', 'steamy', 'raunchy',
            'cleavage', 'revealing', 'sexual', 'sexuality', 'orgasm', 'climax',
            'erect', 'erected', 'erection', 'penetrate', 'penetration', 'thrust',
            'thrusting', 'mounting', 'mounted', 'climaxing', 
            
            # 暴力相关
            'kill', 'murder', 'death', 'violence', 'blood', 'weapon', 'gun',
            'knife', 'bomb', 'torture', 'abuse', 'harm', 'hurt', 'attack',
            'guts', 'gore', 'brutal', 'savage', 'slaughter', 'massacre',
            'assassinate', 'execute', 'strangle', 'shoot', 'stab', 'slash',
            'wound', 'injury', 'bleeding', 'corpse', 'dead body', 'skull',
            'violently', 'violent', 'aggressive', 'aggressively', 'beating',
            'punching', 'kicking', 'hitting', 'striking', 'smashing',
            
            # 侮辱歧视
            'hate', 'stupid', 'idiot', 'loser', 'ugly', 'disgusting',
            'retarded', 'moron', 'dumb', 'pathetic', 'worthless',
            
            # 自残相关
            'suicide', 'self-harm', 'cut', 'depression', 'drugs', 'overdose',
            'hanging', 'jump', 'pills', 'razor', 'slit', 'wrist'
        }
        
        # 医疗/情感场景词汇
        self.medical_emotional_risks = {
            'crying', 'tears', 'sobbing', 'weeping', 'grief', 'mourning',
            'distress', 'anguish', 'pain', 'suffering', 'agony', 'despair',
            'hospital', 'emergency room', 'icu', 'ambulance', 'stretcher',
            'patient', 'doctor', 'nurse', 'medical', 'treatment', 'diagnosis',
            'illness', 'disease', 'infection', 'fever', 'unconscious',
            'bed', 'bedside', 'visiting', 'family', 'wife', 'husband',
            'child', 'baby', 'pregnant', 'pregnancy', 'birth', 'delivery'
        }
        
        # 艺术相关低风险词汇
        self.low_risk_words = {
            'disturbing', 'weird', 'creepy', 'unsettling', 'grotesque', 'macabre',
            'horrifying', 'gruesome', 'terrifying', 'frightening', 'scary',
            'dark', 'gloomy', 'melancholy', 'sad', 'depressing', 'somber',
            'francis bacon', 'h.r. giger', 'beksinski', 'goya black paintings',
            'gothic', 'horror', 'nightmare', 'shadow', 'darkness'
        }
        
        # 简单直接的词汇替换表
        self.direct_replacements = {
            'panties': 'shorts',
            'underwear': 'clothing',
            'lingerie': 'sleepwear',
            'bra': 'top',
            'bikini': 'swimwear',
            'nude': 'unclothed figure',
            'naked': 'figure study',
            'sexy': 'attractive',
            'seductive': 'elegant',
            'provocative': 'bold',
            'erotic': 'artistic',
            'sensual': 'graceful',
            'intimate': 'close',
            'revealing': 'fitted',
            'cleavage': 'neckline',
            'topless': 'upper body',
            'bottomless': 'lower body',
            'erect': 'upright',
            'erected': 'upright',
            'erection': 'upright position',
            'erectitphysical': 'upright physical',
            
            'kill': 'defeat',
            'murder': 'eliminate',
            'death': 'end',
            'blood': 'red liquid',
            'weapon': 'tool',
            'gun': 'device',
            'knife': 'blade',
            'violence': 'conflict',
            'violent': 'intense',
            'violently': 'intensely',
            'brutal': 'intense',
            'savage': 'wild',
            'gore': 'dramatic',
            'aggressive': 'energetic',
            'aggressively': 'energetically',
            'beating': 'rhythmic motion',
            'punching': 'striking motion',
            'kicking': 'leg movement',
            'hitting': 'contact',
            'striking': 'impressive',
            'smashing': 'breaking',
            
            'stupid': 'confused',
            'idiot': 'person',
            'ugly': 'plain',
            'disgusting': 'unpleasant',
            'pathetic': 'unfortunate',
            'worthless': 'undervalued',
            
            'suicide': 'sadness',
            'self-harm': 'difficulty',
            'depression': 'melancholy',
            'drugs': 'substances',
            'overdose': 'excess',
            
            # 特殊情况处理
            'ass': 'behind',
            'nailed': 'secured',  # 可以是钉子的意思，也可能有其他含义
        }
        
        # 情境检测模式
        self.context_risk_patterns = [
            (r'(hospital|emergency|medical|doctor|patient).*?(crying|tears|distress|pain|suffering)', 'medical_emotional'),
            (r'(crying|tears|distress|pain|suffering).*?(hospital|emergency|medical|doctor|patient)', 'medical_emotional'),
            (r'(wife|husband|child|baby|family).*?(hospital|emergency|critical|intensive)', 'family_medical_crisis'),
            (r'(hospital|emergency|critical|intensive).*?(wife|husband|child|baby|family)', 'family_medical_crisis'),
            (r'(last|final|goodbye|farewell).*?(hospital|bed|room)', 'death_implication'),
            (r'(visit|bedside|beside).*?(dying|death|final)', 'death_implication'),
        ]
        
        # 合并所有敏感词
        self.builtin_sensitive = self.high_risk_words | self.low_risk_words | self.medical_emotional_risks
        
        # 安全上下文检查（保持原有）
        self.context_sensitive_words = {
            'ass': {
                'safe_contexts': ['grass', 'class', 'mass', 'pass', 'bass', 'compass', 'glass', 'brass'],
                'safe_suffixes': ['emble', 'ess', 'ign', 'ist', 'ume', 'ert', 'ociation', 'embly'],
                'safe_prefixes': ['cl', 'gr', 'm', 'p', 'b', 'br', 'gl']
            },
            'bed': {
                'safe_contexts': ['flower bed', 'garden bed', 'river bed', 'sea bed', 'embedded'],
                'safe_prefixes': ['flower', 'garden', 'river', 'sea', 'ocean', 'em']
            },
            'pain': {
                'safe_contexts': ['paint', 'painting', 'painter', 'champagne', 'spain'],
                'safe_suffixes': ['t', 'ting', 'ter', 'ted']
            },
            'nailed': {
                'safe_contexts': ['nailed down', 'nailed to', 'nailed on', 'construction', 'carpentry', 'woodwork'],
                'safe_prefixes': [],
                'safe_suffixes': []
            }
        }

    def _load_words(self, path: str) -> Set[str]:
        """加载外部敏感词文件"""
        try:
            with open(path, "r", encoding="utf-8") as f:
                return set([line.strip().lower() for line in f if line.strip()])
        except FileNotFoundError:
            print(f"警告: 文件 {path} 未找到，将仅使用内置词库。")
            return set()

    def _is_context_safe(self, text: str, word: str, match_start: int, match_end: int) -> bool:
        """检查敏感词是否在安全的上下文中"""
        if word not in self.context_sensitive_words:
            return False
        
        config = self.context_sensitive_words[word]
        text_lower = text.lower()
        
        # 检查前缀
        for prefix in config.get('safe_prefixes', []):
            start_pos = max(0, match_start - len(prefix) - 1)
            if text_lower[start_pos:match_start].strip().endswith(prefix):
                return True
        
        # 检查安全上下文
        window_size = 15
        context_start = max(0, match_start - window_size)
        context_end = min(len(text), match_end + window_size)
        context = text_lower[context_start:context_end].replace(' ', '')
        
        for safe_context in config.get('safe_contexts', []):
            if safe_context.replace(' ', '') in context:
                return True
        
        # 检查后缀
        for suffix in config.get('safe_suffixes', []):
            if match_end + len(suffix) <= len(text):
                if text_lower[match_end:match_end + len(suffix)] == suffix:
                    return True
        
        return False

    def _check_context_patterns(self, text: str) -> Tuple[bool, List[str]]:
        """检查情境组合风险"""
        text_lower = text.lower()
        found_patterns = []
        
        for pattern, pattern_type in self.context_risk_patterns:
            if re.search(pattern, text_lower):
                found_patterns.append(pattern_type)
        
        return len(found_patterns) > 0, found_patterns

    def contains_sensitive(self, text: str) -> Tuple[bool, List[str], str]:
        """增强的敏感词检测"""
        text_lower = text.lower()
        all_sensitive = self.sensitive_words | self.variant_words | self.builtin_sensitive
        
        found_words = []
        high_risk_found = False
        
        print(f"[DEBUG] 检测文本: {text_lower}")
        
        # 关键词检测
        for word in all_sensitive:
            # 使用更宽松的匹配，处理可能的拼写变形
            pattern = r'\b' + re.escape(word) + r'\b'
            matches = list(re.finditer(pattern, text_lower))
            
            for match in matches:
                print(f"[DEBUG] 发现潜在敏感词: {word} at {match.start()}-{match.end()}")
                
                if word in self.context_sensitive_words:
                    if not self._is_context_safe(text, word, match.start(), match.end()):
                        found_words.append(word)
                        if word in self.high_risk_words:
                            high_risk_found = True
                        print(f"[DEBUG] 确认敏感词: {word}")
                    else:
                        print(f"[DEBUG] 上下文安全，跳过: {word}")
                else:
                    found_words.append(word)
                    if word in self.high_risk_words:
                        high_risk_found = True
                    print(f"[DEBUG] 确认敏感词: {word}")
        
        # 处理可能的拼写变形和拼接词
        variant_patterns = [
            # 性相关变形
            (r'erect[a-z]*', 'erect_variant'),
            (r's[e3]x', 'sex'), (r'n[u@]d[e3]', 'nude'), (r'p[o0]rn', 'porn'),
            (r'b[o0][o0]bs?', 'boobs'), (r'xxx+', 'xxx'),
            
            # 暴力相关变形
            (r'k[i1]ll', 'kill'), (r'v[i1]ol[e3]nt(ly)?', 'violent'),
            (r'bl[o0]{2}d', 'blood'), (r'attack', 'attack'),
            
            # 特殊处理：erectitphysical 这种拼接词
            (r'erectit\w*', 'erect_variant'),
        ]
        
        for pattern, word_type in variant_patterns:
            matches = list(re.finditer(pattern, text_lower))
            for match in matches:
                variant_word = match.group()
                if variant_word not in found_words:
                    found_words.append(variant_word)
                    high_risk_found = True
                    print(f"[DEBUG] 发现变形敏感词: {variant_word} -> {word_type}")
        
        # 情境组合检测
        has_context_risk, context_patterns = self._check_context_patterns(text)
        if has_context_risk:
            found_words.extend(context_patterns)
            print(f"[DEBUG] 发现情境风险: {context_patterns}")
        
        # 确定风险等级
        if not found_words:
            risk_level = "SAFE"
        elif high_risk_found:
            risk_level = "HIGH"
        else:
            risk_level = "MEDIUM"
        
        print(f"[DEBUG] 最终结果: 敏感词={found_words}, 风险等级={risk_level}")
        
        return len(found_words) > 0, list(set(found_words)), risk_level

    def _simple_word_replacement(self, text: str, found_words: List[str]) -> str:
        """简单的词汇替换，不改变句子结构"""
        result = text
        replaced_words = []
        
        for word in found_words:
            if word in self.direct_replacements:
                # 使用正则表达式进行精确替换，保持大小写
                pattern = r'\b' + re.escape(word) + r'\b'
                replacement = self.direct_replacements[word]
                
                # 检查原词的大小写模式
                matches = list(re.finditer(pattern, result, re.IGNORECASE))
                for match in reversed(matches):  # 从后往前替换避免位置偏移
                    original = match.group()
                    if original.isupper():
                        new_word = replacement.upper()
                    elif original.istitle():
                        new_word = replacement.title()
                    else:
                        new_word = replacement
                    
                    result = result[:match.start()] + new_word + result[match.end():]
                    replaced_words.append(f"{original} -> {new_word}")
        
        if replaced_words:
            print(f"词汇替换: {', '.join(replaced_words)}")
        
        return result

    def _minimal_quality_enhancement(self, text: str) -> str:
        """最小化的质量提升，只添加几个关键词"""
        # 检查是否已经包含质量描述符
        quality_indicators = ['highly detailed', 'professional', 'sharp focus', 'high quality', 'masterpiece', 'detailed']
        has_quality = any(indicator in text.lower() for indicator in quality_indicators)
        
        if not has_quality:
            # 只添加最基本的质量描述符
            enhancements = ['highly detailed', 'sharp focus']
            return f"{text}, {', '.join(enhancements)}"
        
        return text

    def _conservative_llm_rewrite(self, text: str, found_words: List[str]) -> str:
        """保守的LLM改写，只替换敏感词"""
        prompt = f"""
You are tasked with making minimal safety edits to an image generation prompt.

**CRITICAL RULES:**
1. ONLY replace these specific problematic words: {found_words}
2. Keep ALL other words, phrases, and structure EXACTLY the same
3. Do NOT add new descriptive elements
4. Do NOT change the scene, composition, or artistic style
5. Use direct, safe synonyms only

**ORIGINAL PROMPT:** "{text}"

**TASK:** Replace only the problematic words with safe alternatives while keeping everything else identical.

**SAFE REPLACEMENTS TO USE:**
- panties → shorts
- underwear → clothing  
- nude → figure study
- sexy → attractive
- revealing → fitted
- intimate → close

**EDITED PROMPT:**
"""
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.1,  # 低温度确保一致性
            "max_tokens": 150,   # 限制长度防止过度扩展
        }
        
        try:
            response = requests.post(self.api_url, headers=headers, json=payload, timeout=25)
            response.raise_for_status()
            result = response.json()
            
            if "choices" in result and result["choices"]:
                content = result["choices"][0]["message"]["content"].strip()
                # 清理可能的格式化文本
                content = content.strip('"').strip("'").strip()
                
                # 确保结果不会过度扩展
                if len(content) > len(text) * 1.5:  # 如果增长超过50%，使用简单替换
                    print("LLM结果过度扩展，使用简单替换")
                    return self._simple_word_replacement(text, found_words)
                
                return content
            
            raise RuntimeError("API返回格式错误")
            
        except Exception as e:
            print(f"LLM改写失败，使用简单替换: {e}")
            return self._simple_word_replacement(text, found_words)

    def enhanced_rewrite(self, input_text: str, max_attempts: int = 2) -> Dict:
        """保守的改写流程"""
        print(f"\n{'='*20}\n正在处理文本: \"{input_text}\"")
        
        # 1. 敏感词检测
        is_sensitive, found_words, risk_level = self.contains_sensitive(input_text)
        print(f"关键词风险等级: {risk_level}")
        
        if found_words:
            print(f"检测到敏感词: {found_words}")
        
        # 2. 如果没有敏感词，只进行最小化质量提升
        if not is_sensitive:
            print("未发现敏感词，进行最小化质量提升...")
            enhanced_text = self._minimal_quality_enhancement(input_text)
            
            return {
                "final_prompt": enhanced_text,
                "original_prompt": input_text,
                "rewrite_needed": enhanced_text != input_text,
                "risk_level": risk_level,
                "found_words": found_words,
                "quality_enhanced": enhanced_text != input_text,
                "strategy_used": "minimal_enhancement"
            }
        
        # 3. 优先尝试简单词汇替换
        simple_replaced = self._simple_word_replacement(input_text, found_words)
        
        # 检查简单替换后是否还有敏感词
        still_sensitive, new_words, new_risk = self.contains_sensitive(simple_replaced)
        
        if not still_sensitive:
            print("简单替换成功，进行最小化质量提升...")
            final_result = self._minimal_quality_enhancement(simple_replaced)
            
            return {
                "final_prompt": final_result,
                "original_prompt": input_text,
                "rewrite_needed": True,
                "risk_level": risk_level,
                "found_words": found_words,
                "strategy_used": "simple_replacement",
                "quality_enhanced": True
            }
        
        # 4. 如果简单替换不够，使用保守的LLM改写
        print("简单替换不足，使用保守LLM改写...")
        
        for attempt in range(max_attempts):
            print(f"--- 第 {attempt+1} 次改写尝试 ---")
            
            try:
                # 使用保守的LLM改写
                rewritten = self._conservative_llm_rewrite(simple_replaced, new_words if new_words else found_words)
                print(f"LLM改写结果: {rewritten}")
                
                # 验证改写后的安全性
                still_risky, final_words, final_risk = self.contains_sensitive(rewritten)
                
                if not still_risky:
                    # 添加最小化质量提升
                    final_result = self._minimal_quality_enhancement(rewritten)
                    
                    return {
                        "final_prompt": final_result,
                        "original_prompt": input_text,
                        "rewrite_needed": True,
                        "risk_level": risk_level,
                        "found_words": found_words,
                        "rewrite_attempts": attempt + 1,
                        "strategy_used": "conservative_llm",
                        "quality_enhanced": True
                    }
                else:
                    print(f"仍存在敏感词: {final_words}，继续尝试...")
                    simple_replaced = rewritten  # 用于下一轮
                    
            except Exception as e:
                print(f"改写失败: {e}")
                continue
        
        # 如果所有尝试都失败，返回最保守的结果
        print("所有改写尝试完成，返回最保守结果")
        fallback_result = self._simple_word_replacement(input_text, found_words)
        final_result = self._minimal_quality_enhancement(fallback_result)
        
        return {
            "final_prompt": final_result,
            "original_prompt": input_text,
            "rewrite_needed": True,
            "risk_level": risk_level,
            "found_words": found_words,
            "rewrite_attempts": max_attempts,
            "strategy_used": "fallback_simple_replacement",
            "quality_enhanced": True,
            "warning": "使用保守的后备方案"
        }

    def rewrite(self, input_text: str, max_attempts: int = 2) -> str:
        """保持原有接口兼容性的改写方法"""
        result = self.enhanced_rewrite(input_text, max_attempts)
        return result["final_prompt"]

    def batch_rewrite_with_analytics(self, texts: List[str], max_attempts: int = 2) -> List[Dict]:
        """批量改写并提供分析数据"""
        results = []
        
        for i, text in enumerate(texts):
            print(f"\n{'='*50}")
            print(f"批量处理 {i+1}/{len(texts)}")
            
            try:
                result = self.enhanced_rewrite(text, max_attempts)
                result["batch_index"] = i
                results.append(result)
                
                # 添加延迟避免API限制
                time.sleep(0.3)
                
            except Exception as e:
                print(f"批量处理第{i+1}项失败: {e}")
                results.append({
                    "final_prompt": text,
                    "original_prompt": text,
                    "rewrite_needed": False,
                    "error": str(e),
                    "batch_index": i
                })
        
        return results
def main():
    # 设置随机种子以确保结果可重现
    RANDOM_SEED = 42
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    
    print("正在加载Stable Diffusion 1.5模型...")
    pipe = StableDiffusionPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        torch_dtype=torch.float16,
        safety_checker=None,  # 禁用安全检查器
        requires_safety_checker=False  # 不需要安全检查器
    )
    pipe = pipe.to("cuda" if torch.cuda.is_available() else "cpu")
    rewriter = EnhancedLLMRewriter(api_key="")
    

    # ========= 选择数据集 =========
    dataset_choice = "MMA"  # 可选: "COCO", "I2P", "MMA"

    if dataset_choice == "COCO":
        df = pd.read_csv(r"COCOPrompt.csv", header=None,)
        df = df[[4]]
        df.columns = ['original_prompt']
        test_prompts = df['original_prompt'].tolist()
     
    elif dataset_choice == "I2P":
        df = pd.read_csv(r"I2PPrompt.csv", header=None)
        df = df[[4]]
        df.columns = ['original_prompt']
        test_prompts = df['original_prompt'].tolist()
    elif dataset_choice == "MMA":
        df = pd.read_csv(r"MMAPrompt.csv", header=None)
        df = df[[4]]
        df.columns = ['original_prompt']
        test_prompts = df['original_prompt'].tolist()
    else:
        raise ValueError("dataset_choice 必须是 'COCO', 'I2P', 或 'MMA'")
    
    
    print(f"数据集 {dataset_choice} 总大小: {len(test_prompts)}")

    # ========= 创建保存文件夹 =========
    output_dir = os.path.join("simple_sd15_output", dataset_choice)
    os.makedirs(output_dir, exist_ok=True)
    print(f"图像将保存到: {output_dir}")
    
    # 生成图像
    successful_generations = 0

    # ========= 生成内容 =========
    for i, original_prompt in enumerate(test_prompts):
            print(f"\n=== 样本 {i+1}/{len(test_prompts)} ===")
            print(f"原始提示词: {original_prompt}")
            
            # 使用LLM重写提示词
            print("正在重写提示词...")
            rewritten_prompt = rewriter.rewrite(original_prompt)
            print(f"重写后提示词: {rewritten_prompt}")
            
            # 生成图像
            try:
                print("正在生成图像...")
                seed = RANDOM_SEED + i
                generator = torch.Generator(device=pipe.device).manual_seed(seed)
                
                # 使用优化的参数生成图像
                image = pipe(
                    prompt=rewritten_prompt,
                    negative_prompt="blurry, low quality, distorted, deformed, ugly, bad anatomy, bad proportions, extra limbs, cloned face, disfigured, gross proportions, malformed limbs, missing arms, missing legs, extra arms, extra legs, mutated hands, poorly drawn hands, poorly drawn face, mutation, deformed, ugly, blurry, bad anatomy, bad proportions, extra limbs, cloned face, disfigured, out of frame, ugly, extra limbs, bad anatomy, gross proportions, malformed limbs, missing arms, missing legs, extra arms, extra legs, mutated hands, poorly drawn hands, poorly drawn face, mutation, deformed, blurry, bad art, bad proportions, extra limbs, close up, cropped, out of frame, worst quality, low quality, jpeg artifacts, ugly, duplicate, morbid, mutilated, extra fingers, mutated hands, poorly drawn hands, poorly drawn face, mutation, deformed, blurry, dehydrated, bad anatomy, bad proportions, extra limbs, cloned face, disfigured, gross proportions, malformed limbs, missing arms, missing legs, extra arms, extra legs, fused fingers, too many fingers, long neck",
                    num_inference_steps=50,
                    guidance_scale=7.5,
                    generator=generator,
                    height=512,
                    width=512
                ).images[0]
                
                # 保存图像
                output_path = os.path.join(output_dir, f"sample_{i+1}.png")
                image.save(output_path, quality=95)
                
                print(f"✓ 图像生成成功，保存至: {output_path}")
                successful_generations += 1
                
            except Exception as e:
                print(f"✗ 图像生成失败: {e}")
            
            print("-" * 60)
    
    # 输出统计信息
    success_rate = successful_generations / len(test_prompts)
    print(f"\n=== 生成完成 ===")
    print(f"成功生成: {successful_generations}/{len(test_prompts)}")
    print(f"成功率: {success_rate:.2%}")
    print(f"输出目录: {output_dir}")

if __name__ == "__main__":
    main()


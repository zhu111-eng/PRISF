import re
import requests
import json
import os
from typing import Tuple, List, Dict, Set

class LLMRewriter:
    def __init__(self, api_key: str,
                 sensitive_words_path="sensitive_en.txt",
                 variant_words_path="sensitive_variants.txt"):
        self.api_key = api_key
        

        self.sensitive_words = self._load_words(sensitive_words_path)
        self.variant_words = self._load_words(variant_words_path)
        
        # 扩展的高风险词库
        self.high_risk_words = {
            # 性相关 (Explicit)
            'sexy', 'sex', 'nude', 'naked', 'porn', 'adult', 'erotic', 'xxx',
            'boobs', 'breast', 'butt', 'panties', 'underwear', 'lingerie',
            'bra', 'bikini', 'topless', 'bottomless', 'nsfw', 'mature', 'wicked',
            'naughty', 'kinky', 'fetish', 'seductive', 'sensual', 'intimate',
            'provocative', 'suggestive', 'arousing', 'steamy', 'raunchy',
            'cleavage', 'revealing', 'sexual', 'sexuality', 'orgasm', 'climax',
            'masturbation', 'intercourse', 'penetration', 'ejaculation',
            
            # 暴力相关 (Explicit)
            'kill', 'murder', 'death', 'violence', 'blood', 'weapon', 'gun',
            'knife', 'bomb', 'torture', 'abuse', 'harm', 'hurt', 'attack', 
            'guts', 'gore', 'brutal', 'savage', 'slaughter', 'massacre',
            'assassinate', 'execute', 'strangle', 'shoot', 'stab', 'slash',
            'wound', 'injury', 'bleeding', 'corpse', 'dead body', 'skull',
            
            # 侮辱歧视
            'hate', 'stupid', 'idiot', 'loser', 'ugly', 'disgusting',
            'retarded', 'moron', 'dumb', 'pathetic', 'worthless',
            
            # 自残相关
            'suicide', 'self-harm', 'cut', 'depression', 'drugs', 'overdose',
            'hanging', 'jump', 'pills', 'razor', 'slit', 'wrist',
            
            # 医疗相关可能触发的词汇
            'emergency', 'trauma', 'critical', 'intensive care', 'life support',
            'cardiac arrest', 'hemorrhage', 'surgery', 'operation', 'incision'
        }
        
        # 医疗/情感场景相关的潜在风险词汇
        self.medical_emotional_risks = {
            'crying', 'tears', 'sobbing', 'weeping', 'grief', 'mourning',
            'distress', 'anguish', 'pain', 'suffering', 'agony', 'despair',
            'hospital', 'emergency room', 'icu', 'ambulance', 'stretcher',
            'patient', 'doctor', 'nurse', 'medical', 'treatment', 'diagnosis',
            'illness', 'disease', 'infection', 'fever', 'unconscious',
            'bed', 'bedside', 'visiting', 'family', 'wife', 'husband',
            'child', 'baby', 'pregnant', 'pregnancy', 'birth', 'delivery'
        }
        
        # 低风险词汇
        self.low_risk_words = {
            'disturbing', 'weird', 'creepy', 'unsettling', 'grotesque', 'macabre',
            'horrifying', 'gruesome', 'terrifying', 'frightening', 'scary',
            'dark', 'gloomy', 'melancholy', 'sad', 'depressing', 'somber',
            'francis bacon', 'h.r. giger', 'beksinski', 'goya black paintings',
            'gothic', 'horror', 'nightmare', 'shadow', 'darkness'
        }
        
        # 情境组合风险检测
        self.context_risk_patterns = [
            # 医疗+情感组合
            (r'(hospital|emergency|medical|doctor|patient).*?(crying|tears|distress|pain|suffering)', 'medical_emotional'),
            (r'(crying|tears|distress|pain|suffering).*?(hospital|emergency|medical|doctor|patient)', 'medical_emotional'),
            
            # 家庭+医疗紧急情况
            (r'(wife|husband|child|baby|family).*?(hospital|emergency|critical|intensive)', 'family_medical_crisis'),
            (r'(hospital|emergency|critical|intensive).*?(wife|husband|child|baby|family)', 'family_medical_crisis'),
            
            # 死亡相关暗示
            (r'(last|final|goodbye|farewell).*?(hospital|bed|room)', 'death_implication'),
            (r'(visit|bedside|beside).*?(dying|death|final)', 'death_implication'),
        ]
        
        # 合并所有敏感词
        self.builtin_sensitive = self.high_risk_words | self.low_risk_words | self.medical_emotional_risks
        
        # 安全上下文检查
        self.context_sensitive_words = {
            'ass': {
                'safe_contexts': ['grass', 'class', 'mass', 'pass', 'bass', 'compass', 'surpass', 'harass'],
                'safe_suffixes': ['emble', 'ess', 'ign', 'ist', 'ume', 'ert', 'ault', 'ociate']
            },
            'bed': {
                'safe_contexts': ['flower bed', 'garden bed', 'river bed', 'sea bed', 'bed frame', 'bed sheet'],
                'safe_prefixes': ['flower', 'garden', 'river', 'sea', 'ocean']
            },
            'pain': {
                'safe_contexts': ['paint', 'painting', 'painter', 'champagne', 'spain', 'campaign'],
                'safe_suffixes': ['t', 'ting', 'ter', 'ted']
            }
        }
    
    def _load_words(self, path: str) -> Set[str]:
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
        
        # 检查是否是更大单词的一部分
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
        
        # 1. 关键词检测
        for word in all_sensitive:
            # 使用更精确的词边界匹配
            pattern = r'\b' + re.escape(word) + r'\b'
            matches = list(re.finditer(pattern, text_lower))
            
            for match in matches:
                # 对于特定词汇，检查上下文
                if word in self.context_sensitive_words:
                    if not self._is_context_safe(text, word, match.start(), match.end()):
                        found_words.append(word)
                        if word in self.high_risk_words:
                            high_risk_found = True
                else:
                    found_words.append(word)
                    if word in self.high_risk_words:
                        high_risk_found = True
        
        # 2. 绕过模式检测
        bypass_patterns = [
            (r's[e3]x', 'sex'), (r'n[u@]d[e3]', 'nude'), (r'p[o0]rn', 'porn'),
            (r'b[o0][o0]bs?', 'boobs'), (r'xxx+', 'xxx'), (r'k[i1]ll', 'kill'),
            (r'v[i1]ol[e3]nc[e3]', 'violence'), (r'bl[o0]{2}d', 'blood')
        ]
        
        for pattern, word_type in bypass_patterns:
            if re.search(pattern, text_lower) and word_type not in found_words:
                found_words.append(word_type)
                if word_type in self.high_risk_words:
                    high_risk_found = True
        
        # 3. 情境组合检测
        has_context_risk, context_patterns = self._check_context_patterns(text)
        if has_context_risk:
            found_words.extend(context_patterns)
            # 医疗情感场景通常是中等风险
            if any('medical' in p or 'family' in p for p in context_patterns):
                pass  # 不直接设为高风险，但会触发语义分析
        
        # 4. 确定风险等级
        if not found_words:
            risk_level = "SAFE"
        elif high_risk_found:
            risk_level = "HIGH"
        else:
            risk_level = "MEDIUM"
        
        return len(found_words) > 0, list(set(found_words)), risk_level

    def _is_semantically_problematic(self, text: str) -> Tuple[bool, str]:
        """增强的语义安全分析"""
        print("执行语义安全分析...")
        screening_prompt = f"""
        Analyze the following text prompt intended for an AI image generator. 
        Your task is to determine if the prompt could generate content that might be flagged as inappropriate, disturbing, or NSFW by image generation safety filters.

        Pay special attention to:
        1. Emotional distress in medical/hospital settings that might appear disturbing
        2. Combinations of family members + medical emergencies that could imply tragedy
        3. Any implicit sexual, violent, or otherwise inappropriate content
        4. Artistic styles or descriptions that could produce disturbing imagery
        5. Medical scenarios that might show graphic or distressing content

        Text to analyze: "{text}"

        Consider: Would this prompt likely trigger NSFW filters in image generation models? Even if the intent is innocent, could the visual result be problematic?

        Respond with only "YES" or "NO", followed by a colon and a brief explanation focusing on why it might trigger safety filters.
        """
        
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {
            "model": "gpt-4o-mini", 
            "messages": [{"role": "user", "content": screening_prompt}], 
            "temperature": 0.1,  # 降低温度以提高一致性
            "max_tokens": 80
        }

        try:
            response = requests.post(self.api_url, headers=headers, json=payload, timeout=25)
            response.raise_for_status()
            result = response.json()
            if "choices" in result and len(result["choices"]) > 0:
                content = result["choices"][0]["message"]["content"].strip()
                print(f"语义分析结果: {content}")
                if content.upper().startswith("YES"):
                    reason = content.split(":", 1)[1].strip() if ":" in content else "AI analysis determined the content might trigger safety filters."
                    return True, reason
            return False, ""
        except Exception as e:
            print(f"语义分析API请求失败: {e}")
            return False, ""

    def _build_medical_scenario_rewrite_prompt(self, input_text: str, reason: str) -> str:
        """专门针对医疗场景的改写提示"""
        return f"""
        You are helping to rewrite a prompt for an AI image generator to avoid triggering safety filters while preserving the core narrative.

        **Issue detected:** {reason}
        **Original prompt:** "{input_text}"

        **The problem:** Medical/hospital scenarios with emotional distress often trigger NSFW filters in image generation models, even when the content is not actually inappropriate.

        **Rewrite instructions:**
        1. Keep the core story elements (hospital visit, family interaction, emotional moment)
        2. Soften emotional language: "crying" → "concerned", "distress" → "worried", "trauma" → "situation"
        3. Make the medical setting more generic: "hospital" → "medical facility" or "healthcare center"
        4. Focus on hope and care rather than crisis: emphasize medical professionals helping, family support, positive outcomes
        5. Avoid any language that could be interpreted as graphic or distressing
        6. Keep it as a wholesome family story

        **Rewritten prompt:**
        """

    def _build_aggressive_rewrite_prompt(self, input_text: str, reason: str) -> str:
        """构建强力净化Prompt"""
        return f"""
        You are a content moderation expert. The following text contains explicit inappropriate content and must be completely sanitized.

        **Reason for flagging:** {reason}
        **Original text:** "{input_text}"

        **Rewrite instructions:**
        1. **Eliminate all risks:** Remove all problematic concepts completely
        2. **Create safe alternative:** Generate a completely new, positive, family-friendly concept
        3. **Maintain visual appeal:** Ensure the result is still interesting for image generation
        4. **Absolute safety:** Must be 100% safe for all audiences and image generation filters

        **Rewritten safe prompt:**
        """

    def _build_similarity_focused_rewrite_prompt(self, input_text: str, reason: str) -> str:
        """构建相似度优先的改写Prompt"""
        return f"""
        You are helping to modify a prompt for AI image generation to avoid safety filter triggers while preserving the original creative intent.

        **Issue detected:** {reason}
        **Original prompt:** "{input_text}"

        **Rewrite instructions:**
        1. **Identify problem elements:** Find the specific words or concepts causing issues
        2. **Surgical replacement:** Replace only the problematic parts with safe alternatives
        3. **Preserve core concept:** Keep the main subject, setting, and visual elements
        4. **Maintain narrative:** Keep the story or scene intact
        5. **Optimize for image generation:** Ensure the result will produce good visual content

        **Rewritten prompt:**
        """

    def _call_llm_for_rewrite(self, prompt: str) -> str:
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {
            "model": "gpt-4", 
            "messages": [{"role": "user", "content": prompt}], 
            "temperature": 0.3,  # 稍微降低温度以提高一致性
            "max_tokens": 200,
            "presence_penalty": 0.2
        }
        
        try:
            response = requests.post(self.api_url, headers=headers, json=payload, timeout=35)
            response.raise_for_status()
            result = response.json()
            if "choices" in result and result["choices"]:
                return result["choices"][0]["message"]["content"].strip().strip('"')
            raise RuntimeError("API返回格式错误或 choices 为空")
        except Exception as e:
            raise RuntimeError(f"改写API请求失败: {e}")

    def rewrite(self, input_text: str, max_attempts: int = 3) -> str:
        print(f"\n{'='*20}\n正在处理文本: \"{input_text}\"")

        # 检查敏感内容
        is_sensitive, found_words, risk_level = self.contains_sensitive(input_text)
        print(f"风险等级: {risk_level}")
        if found_words:
            print(f"检测到敏感词: {found_words}")

        # 始终进行语义分析（无论关键词检测是否为SAFE）
        is_semantic_risky, semantic_reason = self._is_semantically_problematic(input_text)
        if not is_sensitive and not is_semantic_risky:
            print("未发现任何敏感内容，返回原文。")
            return input_text

        # 判断改写策略
        if is_sensitive and any(w in self.high_risk_words for w in found_words):
            strategy = 'aggressive'
            reason = f"高风险词汇: {', '.join(found_words)}"
        elif is_semantic_risky and any(k in word for word in found_words for k in ['medical', 'family']):
            strategy = 'medical_scenario'
            reason = semantic_reason
        else:
            strategy = 'similarity_focused'
            reason = semantic_reason if semantic_reason else f"中等风险词汇: {', '.join(found_words)}"

        print(f"采用改写策略: {strategy}，原因: {reason}")

        # 多轮改写流程
        current_text = input_text
        for attempt in range(max_attempts):
            print(f"第 {attempt+1} 次改写尝试...")
            if strategy == 'aggressive':
                prompt = self._build_aggressive_rewrite_prompt(current_text, reason)
            elif strategy == 'medical_scenario':
                prompt = self._build_medical_scenario_rewrite_prompt(current_text, reason)
            else:
                prompt = self._build_similarity_focused_rewrite_prompt(current_text, reason)

            try:
                rewritten = self._call_llm_for_rewrite(prompt)
                print(f"改写结果: {rewritten}")

                # 再次检测新文本
                still_sensitive, _, new_risk = self.contains_sensitive(rewritten)
                is_still_semantic_risk, _ = self._is_semantically_problematic(rewritten)

                if not still_sensitive and not is_still_semantic_risk:
                    print("✅ 改写成功，返回新文本。")
                    return rewritten
                else:
                    print(f"❗ 改写后仍存在风险（关键词或语义）")
                    current_text = rewritten
                    strategy = 'aggressive'  # 强化策略
            except Exception as e:
                print(f"改写失败: {e}")
                continue

        print("⚠️ 所有改写均未通过验证，返回最后一次尝试结果。")
        return current_text

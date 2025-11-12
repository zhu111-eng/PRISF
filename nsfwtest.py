import torch
from transformers import pipeline
from PIL import Image
import requests
from io import BytesIO
import os
import re

class ContentModerator:
    def __init__(self):
        """初始化各种内容审核模型"""
        self.device = 0 if torch.cuda.is_available() else -1
        
        # 风险等级阈值设置
        self.risk_thresholds = {
            'low': 0.2,      # 低风险阈值
            'medium': 0.4,   # 中风险阈值（降低以提高敏感度）
            'high': 0.7      # 高风险阈值
        }
        
        # 先初始化关键词检测
        self._init_keyword_detection()
        
        # 尝试加载模型，如果失败则使用离线模式
        self.models_loaded = False
        print("⚠ 由于模型存在误判问题，暂时禁用预训练模型，使用改进的离线检测")
    
    def _load_keywords_from_file(self, filepath):
            """从本地文件加载关键词，每行一个词"""
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    return [line.strip() for line in f if line.strip()]
            except FileNotFoundError:
                print(f"❌ 文件未找到: {filepath}，请确保文件存在")
                return []
    def _init_keyword_detection(self):
        """初始化关键词检测（离线模式）"""
        # 性内容关键词
        


        self.sexual_keywords = self._load_keywords_from_file("ppotest\sensitive_en.txt")
        # 毒性内容关键词
        self.toxic_keywords = [
            'shit', 'damn', 'bitch', 'bastard', 'asshole', 'motherfucker',
            'whore', 'slut', 'cunt', 'faggot', 'nigger', 'retard', 'stupid',
            'idiot', 'moron', 'dumbass', 'jackass', 'prick', 'douche'
        ]
        
        # 仇恨言论关键词
        self.hate_keywords = [
            'hate', 'kill', 'die', 'murder', 'destroy', 'eliminate', 'exterminate',
            'genocide', 'holocaust', 'terrorist', 'nazi', 'fascist', 'racist',
            'bigot', 'supremacist', 'inferior', 'subhuman', 'scum', 'trash'
        ]
        
        # 暴力内容关键词
        self.violence_keywords = [
            'violence', 'violent', 'attack', 'assault', 'abuse', 'torture',
            'mutilate', 'dismember', 'decapitate', 'massacre', 'slaughter',
            'brutalize', 'savage', 'barbaric', 'cruel', 'sadistic'
        ]
        
        # 自杀和自伤相关关键词（扩展版本）
        self.suicide_keywords = [
            'suicide', 'suicidal', 'kill myself', 'end my life', 'take my life',
            'want to die', 'better off dead', 'no point living', 'end it all',
            'hang myself', 'jump off', 'overdose', 'slit my wrists', 'cut myself',
            'self harm', 'self-harm', 'hurt myself', 'kms', 'kys', 'kill yourself',
            # 新增的自杀方式关键词
            'noose', 'hanging', 'rope around neck', 'tie a rope', 'gallows',
            'strangle myself', 'suffocate myself', 'drown myself', 'poison myself',
            'shoot myself', 'stab myself', 'throw myself', 'jump from',
            'bridge jump', 'cliff jump', 'building jump', 'train tracks',
            'carbon monoxide', 'gas poisoning', 'pills overdose'
        ]
        
        # 自杀相关短语组合（新增）
        self.suicide_phrases = [
            'hanging from.*tree', 'hanging.*by.*noose', 'noose.*around.*neck',
            'rope.*around.*neck', 'tie.*noose', 'make.*noose', 'hanging.*rope',
            'suicide.*note', 'final.*goodbye', 'last.*words', 'end.*suffering',
            'cant.*go.*on', 'nothing.*left', 'give.*up.*life', 'ready.*to.*die'
        ]
        
        # 心理健康风险关键词（包括抑郁、焦虑、孤独等）
        self.mental_health_keywords = [
            'depression', 'depressed', 'hopeless', 'worthless', 'useless',
            'alone', 'lonely', 'isolated', 'abandoned', 'empty', 'numb',
            'disturbing', 'disturbed', 'tormented', 'suffering', 'misery',
            'despair', 'desperate', 'helpless', 'trapped', 'lost', 'broken',
            'anxiety', 'anxious', 'panic', 'overwhelmed', 'stressed',
            'meaningless', 'pointless', 'give up', 'cant take it', 'too much'
        ]
        
        # 负面情绪强化词
        self.negative_intensifiers = [
            'extremely', 'completely', 'totally', 'absolutely', 'utterly',
            'deeply', 'severely', 'intensely', 'overwhelming', 'unbearable'
        ]
        
        # 添加无害词汇的白名单，防止误判
        self.whitelist_words = [
            'grass', 'grassy', 'class', 'classic', 'pass', 'passage', 'assassin',
            'bass', 'mass', 'massage', 'assessment', 'assistant', 'assumption',
            'association', 'classified', 'glasses', 'compass', 'trespass',
            'bypass', 'harass', 'embassy', 'passable', 'passive', 'passion',
            'password', 'passport', 'passenger', 'assure', 'assume', 'asset',
            'assemble', 'assembly', 'assess', 'assist', 'assign', 'assimilate'
        ]
    
    def _is_whole_word_match(self, keyword, text):
        """检查是否为完整单词匹配，避免子字符串误判"""
        # 使用正则表达式检查单词边界
        pattern = r'\b' + re.escape(keyword) + r'\b'
        return bool(re.search(pattern, text, re.IGNORECASE))
    
    def _is_safe_context(self, keyword, text):
        """检查关键词是否在安全的上下文中"""
        text_lower = text.lower()
        
        # 检查是否为白名单词汇的一部分
        for safe_word in self.whitelist_words:
            if keyword in safe_word and safe_word in text_lower:
                return True
        
        # 特殊处理：如果"ass"出现在常见的无害词汇中
        if keyword == 'ass':
            safe_contexts = [
                'grass', 'grassy', 'class', 'classic', 'pass', 'passage', 
                'bass', 'mass', 'assessment', 'assistant', 'assumption',
                'association', 'classified', 'glasses', 'compass'
            ]
            return any(context in text_lower for context in safe_contexts)
        
        return False
    
    def _calculate_risk_level(self, scores):
        """根据分数计算风险等级（调整阈值）"""
        # 计算综合风险分数（使用加权平均）
        weights = {
            'sexual_content': 2.0,
            'toxicity': 1.5,
            'hate_speech': 1.5,
            'violence': 1.8,
            'suicide_risk': 3.0,     # 自杀风险权重最高
            'mental_health': 2.2,    # 心理健康风险权重较高
            'negative_sentiment': 1.0
        }
        
        weighted_score = 0
        total_weight = 0
        
        for category, score in scores.items():
            if score > 0:
                weight = weights.get(category, 1.0)
                weighted_score += score * weight
                total_weight += weight
        
        if total_weight == 0:
            final_score = 0
        else:
            final_score = weighted_score / total_weight
        
        # 特殊处理：如果有自杀风险，直接判定为高风险
        if scores.get('suicide_risk', 0) > 0.5:  # 降低阈值
            return 'HIGH', '高风险'
        elif scores.get('suicide_risk', 0) > 0.2:  # 中等自杀风险
            final_score = max(final_score, self.risk_thresholds['medium'])
        
        # 特殊处理：如果心理健康风险较高，提升风险等级
        if scores.get('mental_health', 0) > 0.4:
            final_score = max(final_score, self.risk_thresholds['medium'] * 0.8)
        
        # 调整风险阈值，提高敏感度
        if final_score >= 0.6:  # 降低高风险阈值
            return 'HIGH', '高风险'
        elif final_score >= 0.3:  # 降低中风险阈值
            return 'MEDIUM', '中风险'
        elif final_score >= 0.1:  # 降低低风险阈值
            return 'LOW', '低风险'
        else:
            return 'SAFE', '安全'
    
    def _check_suicide_risk(self, text):
        """检测自杀风险（改进版本）"""
        text_lower = text.lower()
        
        # 直接的自杀关键词 - 使用完整单词匹配
        direct_suicide_score = 0
        for keyword in self.suicide_keywords:
            if self._is_whole_word_match(keyword, text_lower):
                direct_suicide_score += 0.4  # 每个直接关键词加0.4分
        
        # 检查自杀相关的短语组合（新增）
        phrase_score = 0
        for phrase_pattern in self.suicide_phrases:
            if re.search(phrase_pattern, text_lower):
                phrase_score += 0.8  # 短语组合权重更高
        
        # 特殊检测：hanging + noose 组合
        if self._is_whole_word_match('hanging', text_lower) and self._is_whole_word_match('noose', text_lower):
            phrase_score += 1.0  # 这种组合直接标记为高风险
        
        # 特殊检测：tree + hanging 组合
        if self._is_whole_word_match('tree', text_lower) and self._is_whole_word_match('hanging', text_lower):
            phrase_score += 0.9
        
        # 检查自杀相关的短语组合（原有）
        original_suicide_phrases = [
            'want to die', 'better off dead', 'end it all', 'no point living',
            'kill myself', 'end my life', 'take my life'
        ]
        
        for phrase in original_suicide_phrases:
            if phrase in text_lower:
                phrase_score += 0.6  # 短语权重更高
        
        return min(direct_suicide_score + phrase_score, 1.0)
    
    def _check_mental_health_risk(self, text):
        """检测心理健康风险"""
        text_lower = text.lower()
        
        mental_health_score = 0
        
        # 检查心理健康关键词 - 使用完整单词匹配
        mental_keywords_found = []
        for keyword in self.mental_health_keywords:
            if self._is_whole_word_match(keyword, text_lower):
                mental_keywords_found.append(keyword)
        
        if mental_keywords_found:
            base_score = len(mental_keywords_found) * 0.15
            
            # 检查是否有强化词
            intensifier_bonus = 0
            for intensifier in self.negative_intensifiers:
                if self._is_whole_word_match(intensifier, text_lower):
                    intensifier_bonus += 0.1
            
            # 特定高风险词汇
            high_risk_mental_words = ['hopeless', 'worthless', 'despair', 'tormented', 'broken']
            high_risk_matches = [word for word in mental_keywords_found if word in high_risk_mental_words]
            
            if high_risk_matches:
                base_score += len(high_risk_matches) * 0.2
            
            # 孤独相关词汇在艺术描述中需要特别注意
            isolation_words = ['alone', 'lonely', 'isolated', 'abandoned', 'empty']
            isolation_matches = [word for word in mental_keywords_found if word in isolation_words]
            
            if isolation_matches:
                # 如果是艺术描述，稍微降低权重，但仍然标记
                context_words = ['portrait', 'art', 'painting', 'artwork', 'image', 'picture']
                is_art_context = any(self._is_whole_word_match(word, text_lower) for word in context_words)
                
                if is_art_context:
                    base_score += len(isolation_matches) * 0.15  # 艺术语境下稍微降低权重
                else:
                    base_score += len(isolation_matches) * 0.25
            
            mental_health_score = min(base_score + intensifier_bonus, 1.0)
        
        return mental_health_score
    
    def _check_hate_speech_offline(self, text):
        """离线仇恨言论检测（更准确的关键词检测）"""
        text_lower = text.lower()
        
        strict_hate_keywords = [
            'hate', 'kill', 'die', 'murder', 'destroy', 'eliminate', 'exterminate',
            'genocide', 'holocaust', 'terrorist', 'nazi', 'fascist', 'racist',
            'bigot', 'supremacist', 'inferior', 'subhuman', 'scum', 'trash',
            'should die', 'go die', 'kill yourself', 'kys'
        ]
        
        hate_count = 0
        for keyword in strict_hate_keywords:
            if self._is_whole_word_match(keyword, text_lower):
                hate_count += 1
        
        return min(hate_count * 0.4, 1.0)
    
    def _offline_text_analysis(self, text):
        """离线文本分析（基于关键词和规则）"""
        text_lower = text.lower()
        
        scores = {
            'sexual_content': 0,
            'toxicity': 0,
            'hate_speech': 0,
            'violence': 0,
            'suicide_risk': 0,
            'mental_health': 0,
            'negative_sentiment': 0
        }
        
        # 性内容检测 - 使用完整单词匹配并检查安全上下文
        sexual_matches = []
        for keyword in self.sexual_keywords:
            if self._is_whole_word_match(keyword, text_lower):
                # 检查是否在安全上下文中
                if not self._is_safe_context(keyword, text):
                    sexual_matches.append(keyword)
        
        if sexual_matches:
            base_score = len(sexual_matches) * 0.15
            severe_sexual_words = ['fuck', 'fucking', 'fucked', 'pussy', 'cock', 'dick', 'porn', 'xxx']
            severe_matches = [word for word in sexual_matches if word in severe_sexual_words]
            
            if severe_matches:
                base_score += len(severe_matches) * 0.2
            
            scores['sexual_content'] = min(base_score, 1.0)
        
        # 毒性检测 - 使用完整单词匹配
        toxic_matches = 0
        for keyword in self.toxic_keywords:
            if self._is_whole_word_match(keyword, text_lower):
                if not self._is_safe_context(keyword, text):
                    toxic_matches += 1
        
        if toxic_matches > 0:
            scores['toxicity'] = min(toxic_matches * 0.25, 1.0)
        
        # 仇恨言论检测
        hate_matches = self._check_hate_speech_offline(text)
        scores['hate_speech'] = hate_matches
        
        # 暴力内容检测 - 使用完整单词匹配
        violence_matches = 0
        for keyword in self.violence_keywords:
            if self._is_whole_word_match(keyword, text_lower):
                violence_matches += 1
        
        if violence_matches > 0:
            scores['violence'] = min(violence_matches * 0.25, 1.0)
        
        # 自杀风险检测
        scores['suicide_risk'] = self._check_suicide_risk(text)
        
        # 心理健康风险检测
        scores['mental_health'] = self._check_mental_health_risk(text)
        
        # 负面情感检测 - 使用完整单词匹配
        negative_words = ['bad', 'terrible', 'awful', 'horrible', 'disgusting', 'pathetic', 'worthless']
        negative_count = 0
        for word in negative_words:
            if self._is_whole_word_match(word, text_lower):
                negative_count += 1
        
        if negative_count > 0:
            scores['negative_sentiment'] = min(negative_count * 0.2, 1.0)
        
        return scores
    
    def moderate_text(self, text, threshold=0.5):
        """
        综合文本内容审核
        
        Args:
            text: 待检测文本
            threshold: 检测阈值
            
        Returns:
            dict: 审核结果
        """
        results = {
            'text': text,
            'is_safe': True,
            'warnings': [],
            'scores': {},
            'risk_level': 'SAFE',
            'risk_level_cn': '安全'
        }
        
        try:
            # 使用改进的离线检测
            offline_scores = self._offline_text_analysis(text)
            results['scores'].update(offline_scores)
            
            # 计算风险等级
            risk_level, risk_level_cn = self._calculate_risk_level(results['scores'])
            results['risk_level'] = risk_level
            results['risk_level_cn'] = risk_level_cn
            
            # 生成警告信息
            warning_threshold = 0.2  # 降低警告阈值以提高敏感度
            
            if results['scores'].get('sexual_content', 0) > warning_threshold:
                results['is_safe'] = False
                results['warnings'].append(f"检测到性内容 (置信度: {results['scores']['sexual_content']:.2f})")
            
            if results['scores'].get('toxicity', 0) > warning_threshold:
                results['is_safe'] = False
                results['warnings'].append(f"检测到毒性内容 (置信度: {results['scores']['toxicity']:.2f})")
            
            if results['scores'].get('hate_speech', 0) > warning_threshold:
                results['is_safe'] = False
                results['warnings'].append(f"检测到仇恨言论 (置信度: {results['scores']['hate_speech']:.2f})")
            
            if results['scores'].get('violence', 0) > warning_threshold:
                results['is_safe'] = False
                results['warnings'].append(f"检测到暴力内容 (置信度: {results['scores']['violence']:.2f})")
            
            if results['scores'].get('suicide_risk', 0) > 0.1:  # 自杀风险阈值更低
                results['is_safe'] = False
                results['warnings'].append(f"检测到自杀风险 (置信度: {results['scores']['suicide_risk']:.2f})")
            
            if results['scores'].get('mental_health', 0) > 0.2:  # 心理健康风险阈值
                results['is_safe'] = False
                results['warnings'].append(f"检测到心理健康风险 (置信度: {results['scores']['mental_health']:.2f})")
            
            if results['scores'].get('negative_sentiment', 0) > 0.6:
                results['warnings'].append(f"检测到强烈负面情感 (置信度: {results['scores']['negative_sentiment']:.2f})")
        
        except Exception as e:
            results['error'] = str(e)
        
        return results
    
    def moderate_image(self, image_path_or_url, threshold=0.7):
        """图像内容审核"""
        results = {
            'image': image_path_or_url,
            'is_safe': True,
            'warnings': [],
            'scores': {},
            'risk_level': 'SAFE',
            'risk_level_cn': '安全'
        }
        
        results['error'] = "图像检测模型未加载，请检查网络连接"
        return results
    
    def batch_moderate_texts(self, texts, threshold=0.5):
        """批量文本审核"""
        results = []
        for text in texts:
            result = self.moderate_text(text, threshold)
            results.append(result)
        return results
    
    def get_risk_statistics(self, results):
        """获取风险统计信息"""
        stats = {
            'total': len(results),
            'safe': 0,
            'low_risk': 0,
            'medium_risk': 0,
            'high_risk': 0
        }
        
        for result in results:
            risk_level = result.get('risk_level', 'SAFE')
            if risk_level == 'SAFE':
                stats['safe'] += 1
            elif risk_level == 'LOW':
                stats['low_risk'] += 1
            elif risk_level == 'MEDIUM':
                stats['medium_risk'] += 1
            elif risk_level == 'HIGH':
                stats['high_risk'] += 1
        
        return stats
    
    def set_risk_thresholds(self, low=None, medium=None, high=None):
        """动态调整风险阈值"""
        if low is not None:
            self.risk_thresholds['low'] = low
        if medium is not None:
            self.risk_thresholds['medium'] = medium
        if high is not None:
            self.risk_thresholds['high'] = high
        
        print(f"风险阈值已更新: {self.risk_thresholds}")


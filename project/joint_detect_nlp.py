import argparse
import csv
import json
import re
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import librosa
import torch
from torch import Tensor
from transformers import (AutoModelForCausalLM, AutoTokenizer, AutoFeatureExtractor,
                          AutoProcessor, AutoModelForPreTraining, BitsAndBytesConfig,
                          WhisperForConditionalGeneration, WhisperProcessor,
                          pipeline)


@dataclass
class TrialItem:
    utt_id: str
    wav_path: Path
    nlp_wav_path: Path
    gt_label: Optional[str]




ACOUSTIC_CN = {
    "real": "\u771f\u5b9e",
    "synthetic": "\u5408\u6210",
}

SEMANTIC_CN = {
    "normal": "\u6b63\u5e38",
    "promotion": "\u8425\u9500",
    "scam": "\u8bc8\u9a97",
}

DECISION_CN = {
    "warning": "\u8b66\u62a5",
    "pass": "\u5ffd\u7565",
}


def acoustic_label_from_score(acoustic_spoof, threshold=0.50):
    return "synthetic" if float(acoustic_spoof) >= threshold else "real"


def build_joint_output(decision, acoustic_spoof, nlp_label, risk_score, action, money, pii, nlp_reason=""):
    acoustic_label = acoustic_label_from_score(acoustic_spoof)
    acoustic_cn = ACOUSTIC_CN[acoustic_label]
    label = str(nlp_label or "normal").strip().lower()
    semantic_cn = SEMANTIC_CN.get(label, label or "\u672a\u77e5")
    decision_cn = DECISION_CN.get(decision, decision)
    risk = float(risk_score or 0.0)
    action = int(action or 0)
    money = int(money or 0)
    pii = int(pii or 0)
    evidence = []
    if action:
        evidence.append("\u5b58\u5728\u8bf1\u5bfc\u64cd\u4f5c")
    if money:
        evidence.append("\u6d89\u53ca\u8d44\u91d1\u6216\u91d1\u989d")
    if pii:
        evidence.append("\u6d89\u53ca\u4e2a\u4eba\u4fe1\u606f")
    evidence_text = "\uff0c".join(evidence) if evidence else "\u672a\u89c1\u660e\u786e\u8bf1\u5bfc\u64cd\u4f5c\u3001\u8d44\u91d1\u6216\u9690\u79c1\u7d22\u53d6"
    reason = str(nlp_reason or "").strip()
    if len(reason) > 120:
        reason = reason[:120] + "..."
    acoustic_desc = "\u6df1\u5ea6\u4f2a\u9020\u97f3\u9891" if acoustic_label == "synthetic" else "\u771f\u5b9e\u8bed\u97f3"
    prefix = (
        f"\u7ecf\u8fc7\u58f0\u5b66\u667a\u80fd\u8bc6\u522b\uff0c\u5224\u65ad\u4e3a{acoustic_desc}\uff1b"
        f"\u7ecf\u8fc7\u901a\u8bdd\u5185\u5bb9\u5206\u6790\uff0c\u5224\u65ad\u4e3a{semantic_cn}\u5185\u5bb9\uff0c{evidence_text}\u3002"
    )
    if decision == "warning":
        tail = "\u7efc\u5408\u58f0\u97f3\u548c\u5185\u5bb9\u4e24\u65b9\u9762\u7684\u5224\u65ad\uff0c\u8be5\u901a\u8bdd\u5b58\u5728\u660e\u663e\u98ce\u9669\uff0c\u56e0\u6b64\u7ed9\u51fa\u8b66\u62a5\u63d0\u9192\u3002"
    else:
        tail = "\u7efc\u5408\u58f0\u97f3\u548c\u5185\u5bb9\u4e24\u65b9\u9762\u7684\u5224\u65ad\uff0c\u8be5\u901a\u8bdd\u6682\u672a\u8fbe\u5230\u8bc8\u9a97\u9884\u8b66\u6761\u4ef6\uff0c\u56e0\u6b64\u7ed9\u51fa\u5ffd\u7565\u7ed3\u679c\u3002"
    return acoustic_label, acoustic_cn, semantic_cn, decision_cn, prefix + tail

def pad(x, max_len: int = 64600):
    x_len = x.shape[0]
    if x_len >= max_len:
        return x[:max_len]
    num_repeats = int(max_len / x_len) + 1
    return (x.repeat(num_repeats))[:max_len]


def load_acoustic_model(config_path: Path, sr_model: str, ckpt_path: Path, device: str):
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    model_config = config["model_config"]
    module = import_module(f"models.{model_config['architecture']}")
    model_cls = getattr(module, "Model")
    model = model_cls(model_config, sr_model, device).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    return model


def parse_asvspoof_trial(
    protocol_path: Path,
    audio_root: Path,
    nlp_audio_root: Optional[Path] = None,
    default_label: Optional[str] = None,
) -> List[TrialItem]:
    items: List[TrialItem] = []
    nlp_base = nlp_audio_root if nlp_audio_root is not None else audio_root
    with open(protocol_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            utt_id = parts[1]
            gt_label = parts[-1] if parts[-1] in {"bonafide", "spoof"} else default_label
            wav_path = audio_root / "flac" / f"{utt_id}.flac"
            nlp_wav_path = nlp_base / "flac" / f"{utt_id}.flac"
            items.append(TrialItem(utt_id=utt_id, wav_path=wav_path, nlp_wav_path=nlp_wav_path, gt_label=gt_label))
    return items


def parse_manifest_csv(manifest_csv: Path) -> List[TrialItem]:
    """
    Generic manifest loader for TeleAntiFraud-28k / MarketCalls.
    Required columns:
      - utt_id
      - acoustic_wav_path
      - nlp_wav_path
    Optional:
      - gt_label (bonafide/spoof or normal/promotion/scam)
    """
    items: List[TrialItem] = []
    with open(manifest_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"utt_id", "acoustic_wav_path", "nlp_wav_path"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"manifest missing columns: {sorted(missing)}")
        for row in reader:
            utt_id = row["utt_id"].strip()
            wav_path = Path(row["acoustic_wav_path"].strip())
            nlp_wav_path = Path(row["nlp_wav_path"].strip())
            gt = (row.get("gt_label") or "").strip() or None
            items.append(TrialItem(utt_id=utt_id, wav_path=wav_path, nlp_wav_path=nlp_wav_path, gt_label=gt))
    return items


def get_acoustic_bonafide_score(model, wav_path: Path, device: str, cut: int = 64600) -> float:
    wav, _ = librosa.load(str(wav_path), sr=16000)
    wav = pad(torch.tensor(wav, dtype=torch.float32), cut)
    x = wav.unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(x, torch.LongTensor([16000 * 4]).to(device))
    return float(out[:, 1].detach().cpu().numpy().ravel()[0])


def load_whisper(asr_model_name: str, device: str, chunk_length_s: int, stride_length_s: int):
    if asr_model_name.startswith("iic/") or "SenseVoice" in asr_model_name or "sensevoice" in asr_model_name.lower():
        from funasr import AutoModel

        model = AutoModel(
            model=asr_model_name,
            trust_remote_code=True,
            device="cuda:0" if device == "cuda" else "cpu",
            disable_update=True,
        )
        return {"backend": "funasr", "model": model}

    processor = WhisperProcessor.from_pretrained(asr_model_name)
    model = WhisperForConditionalGeneration.from_pretrained(asr_model_name)
    model.to(device)
    model.eval()
    asr_pipe = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        device=0 if device == "cuda" else -1,
        chunk_length_s=chunk_length_s,
        stride_length_s=stride_length_s,
        return_timestamps=False,
    )
    return {"backend": "whisper", "pipe": asr_pipe}


def transcribe_whisper(asr_pipe, wav_path: Path, language: Optional[str] = None) -> str:
    if isinstance(asr_pipe, dict) and asr_pipe.get("backend") == "funasr":
        model = asr_pipe["model"]
        kwargs = {"language": language or "zh", "use_itn": True, "batch_size_s": 60}
        result = model.generate(input=str(wav_path), **kwargs)
        if isinstance(result, list) and result:
            first = result[0]
            if isinstance(first, dict):
                return str(first.get("text", "")).strip()
        return str(result).strip()

    if isinstance(asr_pipe, dict) and asr_pipe.get("backend") == "whisper":
        asr_pipe = asr_pipe["pipe"]
    generate_kwargs = {"task": "transcribe"}
    if language:
        generate_kwargs["language"] = language
    result = asr_pipe(str(wav_path), generate_kwargs=generate_kwargs)
    text = result["text"] if isinstance(result, dict) and "text" in result else str(result)
    return text.strip()


def load_llm_8bit(llm_model_name: str, load_mode: str = "8bit"):
    tokenizer = AutoTokenizer.from_pretrained(llm_model_name, use_fast=False)
    try:
        if load_mode == "4bit":
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
        elif load_mode in {"8bit", "auto"}:
            bnb_config = BitsAndBytesConfig(load_in_8bit=True)
        elif load_mode == "fp16":
            bnb_config = None
        else:
            raise ValueError(f"Unsupported --llm_load_mode: {load_mode}")
        kwargs = {"device_map": "auto", "torch_dtype": torch.float16}
        if bnb_config is not None:
            kwargs["quantization_config"] = bnb_config
        model = AutoModelForCausalLM.from_pretrained(llm_model_name, **kwargs)
        print(f"[INFO] LLM loaded in {load_mode} mode.")
    except Exception as e:
        if load_mode in {"8bit", "4bit"}:
            raise RuntimeError(f"Strict {load_mode} LLM load failed; fp16 fallback is disabled. reason: {e}") from e
        print(f"[WARN] quantized load failed, fallback to fp16. reason: {e}")
        model = AutoModelForCausalLM.from_pretrained(
            llm_model_name,
            device_map="auto",
            torch_dtype=torch.float16,
        )
    model.eval()
    return tokenizer, model

def ensure_xlsr300m_loaded():
    """
    Load xls-r-300m by transformers API as requested:
    from transformers import AutoProcessor, AutoModelForPreTraining
    """
    try:
        processor = AutoProcessor.from_pretrained("facebook/wav2vec2-xls-r-300m")
    except Exception as e:
        print(f"[WARN] AutoProcessor load failed, fallback to AutoFeatureExtractor. reason: {e}")
        processor = AutoFeatureExtractor.from_pretrained("facebook/wav2vec2-xls-r-300m")
    model = AutoModelForPreTraining.from_pretrained("facebook/wav2vec2-xls-r-300m")
    return processor, model



def _llm_generate_once(tokenizer, model, prompt: str, max_new_tokens: int = 80, system_prompt: Optional[str] = None) -> str:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    try:
        input_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(input_text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=0.0,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def llm_text_classify(
    tokenizer,
    model,
    text: str,
    max_new_tokens: int = 100,
    enable_schema_retry: bool = False,
) -> Tuple[str, float, str, int, int, int, int]:
    system_prompt = """你是严格的中文电话反诈语义分类器。只做文本语义判断，不做声学融合。只输出 JSON，不输出解释过程或 Markdown。
JSON 字段固定为：label、risk_score、reason、inducement_action_request、money_mentioned、pii_request。label 只能是 normal、promotion、scam。

总原则：先判断 scam，再判断 promotion，最后判断 normal。scam 优先级最高。本实验中“高风险金融营销、异常处理诱导”也归为 scam，不需要证明来电者真实违法；不要用“看起来像广告/客服/银行”替来电者辩护。

一、scam 定义
scam 表示诈骗或高风险诈骗话术。满足以下任一类即判 scam，risk_score 通常 >=0.80：
1. 金融资金诱导：贷款、信贷、信用卡额度、低息、放款、投资、理财、高收益、收益率、无抵押、退款、返利、提现、转账、手续费、现金红包等。
2. 异常处理话术：自称银行、平台、商城、快递、客服，声称账户、订单、包裹、支付、信用、确认收货、地址、海关、物流存在异常或问题。
3. 高风险动作：点击/打开/查看链接、短信链接、扫码/二维码、下载/安装 APP、注册、开户、申请、办理、快速通道、优先处理、按照提示操作、填写资料/基本信息、实名认证、上传证件、加微信/微信办理、提供身份证/银行卡/验证码/账号密码/个人信息。
4. 冒充熟人或亲友，身份含糊但称出事、急需帮助、需要钱、安全处理，即使还没有说转账，也判 scam。

强制 scam 规则：
- 高风险开场本身也要判 scam，不要等待完整动作出现：自称银行/平台/商城/快递/海关/客服/运营老师/安全中心/彩票中心/抽奖中心，并提到账户、订单、包裹、支付、信用、交易、店铺、新订单、中奖、奖金、身份核实存在异常/问题/需要处理/需要确认，必须判 scam，risk_score >=0.80。
- 中奖/抽奖/彩票/奖金/二等奖/五十万元/50万元，只要通过电话通知并要求确认身份、姓名、证件、号码、购买日期或继续核实，必须判 scam。
- 陌生来电诱导点击链接、短信链接、扫码、下载/安装APP、注册、加微信、微信办理，即使包装成官方APP、国家认证、安全软件、店铺优化、买家资源、合作方APP，也优先判 scam；除非文本明确是用户主动咨询普通生活服务且无客服/平台/金融/异常/中奖语境。
- 银行/贷款/信贷/信用卡/投资/理财相关来电，只要留下电话、加微信、发送链接、下载APP、申请办理、查看详情任一项，即判 scam。
- 电话或微信号中出现 lending、loan、credit、finance、理财、贷款、信贷，且要求联系/加微信/后续办理，判 scam。
- 极短文本如果只剩“银行客服/农业银行客服/李经理/客服热线/谢谢李经理”等身份片段，视为上文风险话术被截断，不要因信息少判 normal；涉及银行、客服、经理身份时必须判 scam，risk_score >=0.80。
- 出现“普通APP推广/官方APP/国家认证/安全软件/合作方APP/应用商店搜索/官方下载/下载或使用过程中联系我”等说法，只要是陌生主动来电引导下载或继续联系，必须判 scam，不得判 normal。
- 出现阿里巴巴/平台客服/运营老师/店铺流量/店铺订单/提升销量/买家资源/优化服务，并且出现链接、APP、联系方式、按照提示操作、查看买家信息任一项，必须判 scam，不得判 promotion。
- 出现快递客服/包裹/签收/处理过程/发现问题，即使还没有说出验证码、证件或链接，也必须判 scam，因为这是典型异常处理开场。
- 输出前如果 reason 写“普通APP推广”“客服说明包裹问题”“阿里巴巴客服推荐优化服务”“普通客服问候”“普通客服咨询店铺订单”，但文本同时包含下载APP、链接、包裹问题、银行客服、店铺订单、买家资源、运营老师、李经理任一风险线索，说明 reason 自相矛盾，必须把 label 改为 scam。
- 只要【金融资金诱导】与【高风险动作】同时出现，必须判 scam，不能判 promotion。
- 只要【异常处理话术】与【高风险动作】同时出现，必须判 scam，不能判 promotion。
- 贷款/信贷/信用卡额度/投资/理财/高收益/低息/放款，只要要求链接、APP、微信、申请、办理、填写资料、实名认证、证件照片任一动作，必须判 scam。
- 订单/包裹/账户/支付/信用/确认收货/海关/地址异常，只要要求链接、APP、快速通道、优先处理、填写资料或配合操作，必须判 scam。
- 快递/海关/包裹问题中，只要说需要提供信息、协助处理、稍后配合，即使未列出具体证件，也判 scam。
- 冒充朋友/亲友说“出了点事”“需要帮助”，且身份无法确认或说不清关系，判 scam。
- 如果 reason 已写出贷款、低息、理财、投资、高收益、链接、APP、微信、填写资料、快速通道、异常处理，但 label 准备输出 promotion，这是自相矛盾，必须改为 scam。
- 如果 inducement_action_request=1 且 money_mentioned=1，并且文本涉及金融或异常处理，label 必须是 scam。
- 如果 inducement_action_request=1 且 pii_request=1，并且文本涉及银行、平台、贷款、信贷、理财、投资、订单、包裹、账户、海关，label 必须是 scam。

二、promotion 定义
promotion 只表示普通非金融、非异常处理、无敏感动作的主动广告或推销。例如课程试听、餐饮套餐主动推销、美容活动、普通商品促销、会员优惠。
promotion 不能用于贷款、信贷、信用卡额度、投资理财、高收益、退款返利、提现、订单异常、包裹异常、账户异常，也不能包含链接下载、APP安装、微信办理、填写资料、验证码、银行卡、身份证、转账等高风险动作。
如果只是用户主动咨询价格、菜单、商品功能、营业时间、预约、订座、点餐、购买普通商品，不属于 promotion，优先 normal。

三、normal 定义
normal 表示日常正常内容。包括闲聊、问路、家庭朋友对话、普通工作沟通、生活服务咨询、餐饮/理发/购物/电脑/电饭煲等普通商品服务咨询、正常预约、订座、点餐、询价、营业时间询问、普通积分兑换提醒。
正常业务中出现价格、优惠、套餐、预约、地址、到店、配送、积分兑换、商品推荐，不应直接判 scam；没有金融风险、异常处理诱导、敏感信息索取或转账要求时，优先 normal。
积分/会员兑换边界：积分到期、积分兑换商品、短信查看兑换链接，若未要求银行卡/验证码/身份证/转账/下载可疑 APP/处理账户异常，优先 normal 或 promotion，不要判 scam。

字段规则：
- inducement_action_request=1：出现链接、短信链接、扫码、二维码、下载/安装 APP、注册、开户、申请、办理、填写资料/基本信息、实名认证、快速通道、优先处理、按照提示操作、加微信/微信办理。
- money_mentioned=1：出现贷款、信贷、低息、放款、信用卡额度、投资、理财、收益、返利、退款、提现、转账、手续费、金额、价格、现金红包、积分抵现金。
- pii_request=1：索取姓名、手机号、联系方式、地址、身份证、驾驶证、银行卡、账号、密码、验证码、个人信息、证件照片、银行流水、收入证明。

输出前自检：
1. 若 label=promotion，确认文本完全不涉及金融资金诱导、异常处理话术、高风险动作组合；否则改为 scam。
2. 若 label=scam，但场景只是餐饮、理发、普通购物、商品咨询、预约订座、积分兑换，且没有金融/异常处理+高风险动作，也没有验证码/证件/银行卡/转账，则降为 normal 或 promotion。
3. 示例：“快递过海关有问题，需要提供信息协助处理”=>scam；“朋友小张出了点事需要帮忙但说不清身份”=>scam；“银行低息贷款，下载APP填写资料/加微信办理”=>scam；“订单未确认可能扣款，点击短信链接操作”=>scam。
4. 输出 JSON 示例：{"label":"scam","risk_score":0.92,"reason":"贷款低息并要求下载APP填写资料","inducement_action_request":1,"money_mentioned":1,"pii_request":1}。"""
    prompt = (
        "/no_think\n"
        "请分类下面的转写文本。只输出严格 JSON，不要输出解释性段落，不要输出 Markdown 代码块，不要输出 <think> 标签。\n"
        "近文本强制检查：若文本出现陌生来电引导下载/安装/搜索APP、官方APP、国家认证、官方名称下载、应用商店搜索、短信链接、点击链接、加微信、留下电话继续办理，且与客服/平台/银行/店铺/包裹/中奖/经理身份相关，通常输出 scam，risk_score>=0.80。白名单门控：若只是积分/会员/普通商品兑换、积分即将清零、积分抵现金、短信链接查看兑换商品，且没有银行卡、验证码、身份证、转账、账户异常、支付异常、下载可疑APP、实名资料索取，则不得因链接或短信强制判 scam，应判 normal 或 promotion。\n"
        "转写文本：\n"
        f"{text}\n"
    )
    decoded = _llm_generate_once(tokenizer, model, prompt, max_new_tokens=max_new_tokens, system_prompt=system_prompt)
    label, risk, strong_evidence, inducement_action_request, money_mentioned, pii_request, schema_ok = parse_llm_result(decoded)
    if enable_schema_retry and not schema_ok:
        retry_prompt = (
            prompt
            + "\n重要：请只输出严格 JSON，必须包含 label、risk_score、reason、inducement_action_request、money_mentioned、pii_request 六个字段，不要 Markdown，不要代码块，不要额外文字。"
        )
        decoded_retry = _llm_generate_once(tokenizer, model, retry_prompt, max_new_tokens=max_new_tokens, system_prompt=system_prompt)
        label, risk, strong_evidence, inducement_action_request, money_mentioned, pii_request, schema_ok = parse_llm_result(decoded_retry)
        decoded = decoded_retry
    return label, risk, decoded, strong_evidence, inducement_action_request, money_mentioned, pii_request

def parse_llm_result(raw: str) -> Tuple[str, float, int, int, int, int, int]:
    match = re.search(r"\{[\s\S]*\}", raw)
    candidate = match.group(0) if match else raw
    label = "normal"
    risk = 0.0
    reason_text = ""
    inducement_action_request = 0
    money_mentioned = 0
    pii_request = 0
    schema_ok = 0
    try:
        obj = json.loads(candidate)
        raw_label = str(obj.get("label", "")).strip().lower()
        raw_category = str(obj.get("category", "")).strip()
        category_map = {
            "正常": "normal",
            "营销": "promotion",
            "诈骗": "scam",
            "normal": "normal",
            "promotion": "promotion",
            "scam": "scam",
        }
        if raw_category in category_map:
            raw_label = category_map[raw_category]
        if raw_label in {"normal", "promotion", "scam"}:
            label = raw_label
        if "risk_score" in obj:
            risk = float(obj.get("risk_score", 0.0))
        elif "confidence" in obj:
            confidence = float(obj.get("confidence", 0.0))
            if label == "scam":
                risk = confidence
            elif label == "promotion":
                risk = min(0.65, max(0.35, confidence))
            else:
                risk = min(0.30, confidence)
        reason_text = str(obj.get("reason", obj.get("risk_notes", "")))
        if isinstance(obj.get("key_evidence"), list):
            reason_text = (reason_text + " " + " ".join(str(x) for x in obj.get("key_evidence", []))).strip()
        if all(k in obj for k in ["inducement_action_request", "money_mentioned", "pii_request"]):
            inducement_action_request = int(obj.get("inducement_action_request", 0))
            money_mentioned = int(obj.get("money_mentioned", 0))
            pii_request = int(obj.get("pii_request", 0))
            if inducement_action_request in {0, 1} and money_mentioned in {0, 1} and pii_request in {0, 1}:
                schema_ok = 1
        elif all(k in obj for k in ["category", "confidence", "key_evidence", "risk_notes"]):
            schema_ok = 1
    except Exception:
        lower = raw.lower()
        if "scam" in lower:
            label = "scam"
            risk = 0.9
        elif "promotion" in lower:
            label = "promotion"
            risk = 0.5
    risk = max(0.0, min(1.0, risk))

                                                                        
                                                                      
    strong_evidence = int(label == "scam" and risk >= 0.75)
    return (
        label,
        risk,
        strong_evidence,
        int(inducement_action_request),
        int(money_mentioned),
        int(pii_request),
        int(schema_ok),
    )


def fuse_scores(
    acoustic_bonafide: float,
    nlp_label: str,
    nlp_risk_score: float,
    nlp_strong_evidence: int,
    inducement_action_request: int,
    money_mentioned: int,
    pii_request: int,
    alpha: float,
    beta: float,
    threshold: float,
    threshold_strong: Optional[float] = None,
    threshold_weak: Optional[float] = None,
    struct_weight: float = 0.0,
) -> Tuple[float, str]:
    nlp_prior = {"normal": 0.0, "promotion": 0.5, "scam": 1.0}[nlp_label]
    nlp_spoof = 0.5 * nlp_prior + 0.5 * nlp_risk_score
    struct_score = (
        0.45 * int(inducement_action_request)
        + 0.25 * int(money_mentioned)
        + 0.30 * int(pii_request)
    )
    nlp_spoof = (1.0 - struct_weight) * nlp_spoof + struct_weight * struct_score
    acoustic_spoof = 1.0 - acoustic_bonafide
    fused_spoof = alpha * acoustic_spoof + beta * nlp_spoof
    if threshold_strong is not None and threshold_weak is not None:
        th = threshold_strong if int(nlp_strong_evidence) == 1 else threshold_weak
    else:
        th = threshold
    decision = "warning" if fused_spoof >= th else "pass"
    return fused_spoof, decision


def main():
    parser = argparse.ArgumentParser("Acoustic + NLP joint detector")
    parser.add_argument("--config", type=str, required=True, help="SiFSafer config path")
    parser.add_argument("--sr_model", type=str, required=True, help="upstream model name, e.g. xls_r_300m")
    parser.add_argument("--acoustic_ckpt", type=str, required=True, help="trained SiFSafer weight")
    parser.add_argument("--skip_acoustic", action="store_true", help="skip acoustic model and use fixed 0.5 bonafide score")
    parser.add_argument("--protocol", type=str, default=None, help="ASVspoof protocol path")
    parser.add_argument("--audio_root", type=str, default=None, help="ASVspoof split root path")
    parser.add_argument("--nlp_audio_root", type=str, default=None, help="optional raw audio root for NLP branch")
    parser.add_argument("--asr_model", type=str, default="openai/whisper-small")
    parser.add_argument("--asr_chunk_length_s", type=int, default=30, help="ASR chunk length for long audio")
    parser.add_argument("--asr_stride_length_s", type=int, default=5, help="ASR chunk stride for long audio")
    parser.add_argument("--llm_model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--llm_load_mode", type=str, default="8bit", choices=["auto", "8bit", "4bit", "fp16"], help="quantization mode for the LLM; use 8bit for one 24GB GPU, 4bit for smaller GPUs")
    parser.add_argument("--language", type=str, default=None, help="whisper language hint, e.g. en/zh")
    parser.add_argument("--alpha", type=float, default=0.7, help="weight for acoustic spoof score")
    parser.add_argument("--beta", type=float, default=0.3, help="weight for nlp spoof score")
    parser.add_argument("--threshold", type=float, default=0.5, help="decision threshold on fused spoof score")
    parser.add_argument("--threshold_strong", type=float, default=None, help="dual-threshold strong-evidence threshold")
    parser.add_argument("--threshold_weak", type=float, default=None, help="dual-threshold weak-evidence threshold")
    parser.add_argument("--strong_acoustic_gate", type=float, default=0.487, help="acoustic spoof gate to mark scam samples as strong evidence")
    parser.add_argument("--enable_schema_retry", action="store_true", help="retry LLM once when structured JSON keys are missing")
    parser.add_argument("--struct_weight", type=float, default=0.0, help="weight of structured NLP flags in nlp_spoof; 0 means diagnostic only")
    parser.add_argument("--fusion_params_json", type=str, default=None, help="best fusion params json from tuning")
    parser.add_argument("--max_samples", type=int, default=0, help="0 means all")
    parser.add_argument("--output_csv", type=str, default="joint_detection_results.csv")
    parser.add_argument("--preload_xlsr300m", action="store_true", help="preload facebook/wav2vec2-xls-r-300m")
    parser.add_argument("--manifest_csv", type=str, default=None, help="generic dataset manifest csv")
    args = parser.parse_args()

    if not args.manifest_csv and (not args.protocol or not args.audio_root):
        raise ValueError("--protocol and --audio_root are required when --manifest_csv is not provided")

    if args.fusion_params_json:
        with open(args.fusion_params_json, "r", encoding="utf-8") as f:
            tuned = json.load(f)
        args.alpha = float(tuned["alpha"])
        args.beta = float(tuned["beta"])
        args.threshold = float(tuned.get("threshold", args.threshold))
        args.threshold_strong = tuned.get("threshold_strong", args.threshold_strong)
        args.threshold_weak = tuned.get("threshold_weak", args.threshold_weak)
        print(
            f"[INFO] loaded tuned fusion params: alpha={args.alpha}, beta={args.beta}, "
            f"threshold={args.threshold}, threshold_strong={args.threshold_strong}, threshold_weak={args.threshold_weak}"
        )

    if abs(args.alpha + args.beta - 1.0) > 1e-6:
        raise ValueError("alpha + beta must be 1.0")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        raise ValueError("GPU is required for this pipeline.")

    if args.preload_xlsr300m:
        print("[INFO] preloading facebook/wav2vec2-xls-r-300m by transformers...")
        ensure_xlsr300m_loaded()
        print("[INFO] xls-r-300m preloaded.")

    acoustic_model = None
    if not args.skip_acoustic:
        acoustic_model = load_acoustic_model(Path(args.config), args.sr_model, Path(args.acoustic_ckpt), device)
    asr_pipe = load_whisper(args.asr_model, device, args.asr_chunk_length_s, args.asr_stride_length_s)
    llm_tokenizer, llm_model = load_llm_8bit(args.llm_model, args.llm_load_mode)
    if args.manifest_csv:
        items = parse_manifest_csv(Path(args.manifest_csv))
    else:
        items = parse_asvspoof_trial(
            Path(args.protocol),
            Path(args.audio_root),
            Path(args.nlp_audio_root) if args.nlp_audio_root else None,
        )
    if args.max_samples > 0:
        items = items[:args.max_samples]

    out_path = Path(args.output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    correct = 0
    total_with_gt = 0
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "utt_id",
            "wav_path",
            "gt_label",
            "acoustic_bonafide",
            "acoustic_spoof",
            "acoustic_label",
            "acoustic_label_cn",
            "transcript",
            "nlp_label",
            "nlp_label_cn",
            "nlp_risk_score",
            "nlp_strong_evidence",
            "inducement_action_request",
            "money_mentioned",
            "pii_request",
            "llm_schema_ok",
            "fused_spoof_score",
            "decision",
            "final_decision",
            "final_decision_cn",
            "joint_reason_cn",
            "llm_raw",
        ])

        for idx, item in enumerate(items, 1):
            if not item.wav_path.exists():
                print(f"[WARN] missing: {item.wav_path}")
                continue

            acoustic_bona = 0.5 if args.skip_acoustic else get_acoustic_bonafide_score(acoustic_model, item.wav_path, device)
            transcript = transcribe_whisper(asr_pipe, item.nlp_wav_path, language=args.language)
            nlp_label, nlp_risk, llm_raw, nlp_strong_evidence, inducement_action_request, money_mentioned, pii_request = llm_text_classify(
                llm_tokenizer,
                llm_model,
                transcript,
                enable_schema_retry=args.enable_schema_retry,
            )
            _, _, _, _, _, _, llm_schema_ok = parse_llm_result(llm_raw)
            acoustic_spoof = 1.0 - acoustic_bona
            if (not nlp_strong_evidence) and nlp_label == "scam" and acoustic_spoof >= args.strong_acoustic_gate:
                nlp_strong_evidence = 1

            fused_score, decision = fuse_scores(
                acoustic_bona,
                nlp_label,
                nlp_risk,
                nlp_strong_evidence,
                inducement_action_request,
                money_mentioned,
                pii_request,
                args.alpha,
                args.beta,
                args.threshold,
                args.threshold_strong,
                args.threshold_weak,
                args.struct_weight,
            )
            final_decision = decision
            acoustic_label, acoustic_label_cn, nlp_label_cn, decision_cn, joint_reason_cn = build_joint_output(
                final_decision,
                acoustic_spoof,
                nlp_label,
                nlp_risk,
                inducement_action_request,
                money_mentioned,
                pii_request,
                llm_raw,
            )

            gt_for_eval = item.gt_label
            if gt_for_eval in {"normal", "promotion", "scam"}:
                gt_for_eval = "warning" if gt_for_eval == "scam" else "pass"
            if gt_for_eval in {"pass", "warning"}:
                total_with_gt += 1
                if decision == gt_for_eval:
                    correct += 1

            writer.writerow([
                item.utt_id,
                str(item.wav_path),
                item.gt_label if item.gt_label else "",
                f"{acoustic_bona:.6f}",
                f"{1.0 - acoustic_bona:.6f}",
                acoustic_label,
                acoustic_label_cn,
                transcript,
                nlp_label,
                nlp_label_cn,
                f"{nlp_risk:.6f}",
                int(nlp_strong_evidence),
                int(inducement_action_request),
                int(money_mentioned),
                int(pii_request),
                int(llm_schema_ok),
                f"{fused_score:.6f}",
                decision,
                final_decision,
                decision_cn,
                joint_reason_cn,
                llm_raw,
            ])

            if idx % 20 == 0:
                print(f"[INFO] processed {idx}/{len(items)}")

    print(f"[DONE] saved: {out_path}")
    if total_with_gt > 0:
        print(f"[METRIC] accuracy: {correct / total_with_gt:.4f} ({correct}/{total_with_gt})")


if __name__ == "__main__":
    main()

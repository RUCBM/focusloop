"""Per-model adapters for bl_eval.py. Each adapter reproduces that model's official grounding protocol.
Coordinates returned by parse() are fractions of the ORIGINAL image size."""
import json
import re

import torch

REGISTRY = {}


def register(name):
    def deco(cls):
        REGISTRY[name] = cls
        return cls
    return deco


def smart_resize(height, width, factor, min_pixels, max_pixels):
    """Qwen-VL smart_resize (same as transformers' implementation)."""
    import math
    if max(height, width) / min(height, width) > 200:
        raise ValueError("aspect ratio too large")
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


class GenBase:
    """Chat VLM that answers with text; subclasses define messages(), resize(), parse()."""
    max_new_tokens = 128
    model_cls = "AutoModelForImageTextToText"
    chat_kwargs = {}

    def __init__(self, ckpt):
        import transformers
        from transformers import AutoProcessor
        self.processor = AutoProcessor.from_pretrained(ckpt)
        cls = getattr(transformers, self.model_cls)
        self.model = cls.from_pretrained(ckpt, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
        self.setup()

    def setup(self):
        pass

    # -- to override
    def resize(self, image):
        return image

    def messages(self, instruction, ctx):
        raise NotImplementedError

    def parse(self, text, ctx):
        raise NotImplementedError

    # -- common
    def build(self, image, instruction):
        img = self.resize(image)
        ctx = dict(orig_w=image.width, orig_h=image.height, w=img.width, h=img.height)
        msgs = self.messages(instruction, ctx)
        text = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **self.chat_kwargs)
        text = text + ctx.get("assistant_prefix", "")
        inputs = self.processor(text=[text], images=[img], padding=True, return_tensors="pt")
        ctx["n_input_tokens"] = int(inputs["input_ids"].shape[1])
        return {k: v.to("cuda") for k, v in inputs.items()}, ctx

    @torch.inference_mode()
    def run(self, inputs, ctx):
        out = self.model.generate(**inputs, do_sample=False, max_new_tokens=self.max_new_tokens, use_cache=True)
        gen = out[0, inputs["input_ids"].shape[1]:]
        return self.processor.decode(gen, skip_special_tokens=False), int(gen.shape[0])


def last_two_numbers(s):
    nums = re.findall(r"-?\d+(?:\.\d+)?", s)
    return (float(nums[-2]), float(nums[-1])) if len(nums) >= 2 else None


# ------------------------------------------------------------------ Qwen3-VL (reference, already run)
QWEN3_SYSTEM = """You are a helpful assistant. The user will give you an instruction, and you MUST left click on the corresponding UI element via tool call. If you are not sure about where to click, guess a most likely one.\n\n# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "computer_use", "description": "Use a mouse to interact with a computer.\\n* The screen's resolution is 1000x1000.\\n* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the element. \\n* You can only use the left_click action to interact with the computer.", "parameters": {"properties": {"action": {"description": "The action to perform. The available actions are:\\n* `left_click`: Click the left mouse button with coordinate (x, y).", "enum": ["left_click"], "type": "string"}, "coordinate": {"description": "(x, y): The x (pixels from the left edge) and y (pixels from the top edge) coordinates to move the mouse to. Required only by `action=left_click`.", "type": "array"}, "required": ["action"], "type": "object"}}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>"""


@register("qwen3vl")
class Qwen3VL(GenBase):
    def setup(self):
        self.processor.image_processor.size = {"shortest_edge": 32 * 32, "longest_edge": 99999999}

    def resize(self, image):
        h, w = smart_resize(image.height, image.width, 32, 32 * 32, 99999999)
        return image.resize((w, h))

    def messages(self, instruction, ctx):
        return [{"role": "system", "content": [{"type": "text", "text": QWEN3_SYSTEM}]},
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": instruction}]}]

    def parse(self, text, ctx):
        try:
            body = text.split("<tool_call>")[-1].split("</tool_call>")[0]
            c = json.loads(body.strip())["arguments"]["coordinate"]
            return (c[0] / 1000, c[1] / 1000), True
        except Exception:
            p = last_two_numbers(text)
            return ((p[0] / 1000, p[1] / 1000), False) if p else ((0.0, 0.0), False)


@register("kvground")
class KVGround(Qwen3VL):
    """vocaela/kv-ground eval_sspro_hf_dp.py: KV system prompt, [image, instruction], min 65536 / max 99999999 px,
    greedy, max_new_tokens 512, coordinate in <tool_call> JSON scaled /1000."""
    max_new_tokens = 512

    def setup(self):
        self.processor.image_processor.size = {"shortest_edge": 65536, "longest_edge": 99999999}

    def resize(self, image):
        h, w = smart_resize(image.height, image.width, 32, 65536, 99999999)
        return image.resize((w, h))

    def messages(self, instruction, ctx):
        from bl_prompts import KVGROUND_SYSTEM
        return [{"role": "system", "content": [{"type": "text", "text": KVGROUND_SYSTEM}]},
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": instruction}]}]


# ------------------------------------------------------------------ MAI-UI (Tongyi-MAI/MAI-UI, MAI-UI/evaluation/grounding/eval_server.py)
MAI_SYSTEM = (
    "You are a GUI grounding agent. \n"
    "## Task\n"
    "Given a screenshot and the user's grounding instruction. Your task is to accurately locate a UI element based on the user's instructions.\n"
    "First, you should carefully examine the screenshot and analyze the user's instructions,  translate the user's instruction into a effective reasoning process, and then provide the final coordinate.\n"
    "## Output Format\n"
    "Return a json object with a reasoning process in <grounding_think></grounding_think> tags, a [x,y] format coordinate within <answer></answer> XML tags:\n"
    "<grounding_think>...</grounding_think>\n"
    "<answer>\n"
    "{\"coordinate\": [x,y]}\n"
    "</answer>\n"
    "## Input instruction\n"
)


@register("maiui")
class MAIUI(GenBase):
    max_new_tokens = 256

    def resize(self, image):
        h, w = smart_resize(image.height, image.width, 32, 16 * 16 * 4, 6553600)
        return image.resize((w, h))

    def messages(self, instruction, ctx):
        return [{"role": "system", "content": [{"type": "text", "text": MAI_SYSTEM}]},
                {"role": "user", "content": [{"type": "text", "text": instruction + "\n"}, {"type": "image"}]}]

    def parse(self, text, ctx):
        m = re.findall(r"\[(\d+),(\d+)\]", text)
        if not m:
            return (-1.0, -1.0), False
        x, y = map(int, m[0])
        return (x / 1000, y / 1000), True


# ------------------------------------------------------------------ UI-Venus-1.5 (inclusionAI/UI-Venus @ branch UI-Venus-1.5, models/grounding/ui_venus1_5_gd.py)
VENUS15_PROMPT = ("Output the center point of the position corresponding to the following instruction: \n{}. \n\n"
                  "The output should just be the coordinates of a point, in the format [x,y]. Additionally, if the task is "
                  "infeasible (e.g., the task is not related to the image), the output should be [-1,-1].")


@register("venus15")
class Venus15(GenBase):
    max_new_tokens = 128

    def resize(self, image):  # qwen-vl-utils 0.0.14 defaults (factor 28); HF processor then snaps to 32-multiples
        h, w = smart_resize(image.height, image.width, 28, 4 * 28 * 28, 16384 * 28 * 28)
        return image.resize((w, h))

    def messages(self, instruction, ctx):
        if instruction.endswith("."):
            instruction = instruction[:-1]
        return [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": VENUS15_PROMPT.format(instruction)}]}]

    def parse(self, text, ctx):
        t = text.replace("<|im_end|>", "").strip()
        try:
            nums = [int(v) for v in re.findall(r"-?\d+", t.split("]")[0] + "]")]
            if len(nums) == 4:
                p = [(nums[0] + nums[2]) / 2, (nums[1] + nums[3]) / 2]
            elif len(nums) >= 2:
                p = nums[:2]
            else:
                return (-1.0, -1.0), False
            if p == [-1, -1]:
                return (-1.0, -1.0), True
            return (p[0] / 1000, p[1] / 1000), True
        except Exception:
            return (-1.0, -1.0), False


from bl_prompts import OWL15_SYSTEM, QWEN25_TOOLS  # noqa: E402


def set_proc_pixels(processor, min_pixels, max_pixels):
    processor.image_processor.size = {"shortest_edge": min_pixels, "longest_edge": max_pixels}


# ------------------------------------------------------------------ Qwen2.5-VL (ScreenSpot-Pro repo models/qwen2_5vl.py)
QWEN25_GUIDE = "<tool_call>\n{\"name\": \"computer_use\", \"arguments\": {\"action\": \"left_click\", \"coordinate\": ["


@register("qwen25vl")
class Qwen25VL(GenBase):
    max_new_tokens = 128

    def setup(self):
        # official code pre-resizes with max_pixels=99999999 but leaves the processor at its 12.8 MP default, which
        # silently re-downscales >12.8 MP screenshots while the prompt states the larger size; we keep them consistent.
        set_proc_pixels(self.processor, 3136, 99999999)

    def resize(self, image):
        h, w = smart_resize(image.height, image.width, 28, 3136, 99999999)
        return image.resize((w, h))

    def messages(self, instruction, ctx):
        ctx["assistant_prefix"] = QWEN25_GUIDE
        tools = QWEN25_TOOLS.replace("{{screen_width}}", str(ctx["w"])).replace("{{screen_height}}", str(ctx["h"]))
        return [{"role": "system", "content": [{"type": "text", "text": "You are a helpful assistant."},
                                               {"type": "text", "text": tools}]},
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": instruction}]}]

    def parse(self, text, ctx):
        resp = QWEN25_GUIDE + text
        cut = resp.rfind("}")
        resp = resp[: cut + 1] if cut != -1 else resp
        try:
            c = json.loads(resp.split("<tool_call>\n")[1].split("\n</tool_call>")[0])["arguments"]["coordinate"]
            if len(c) == 4:
                c = [(c[0] + c[2]) / 2, (c[1] + c[3]) / 2]
            return (c[0] / ctx["w"], c[1] / ctx["h"]), True
        except Exception:
            return (-1.0, -1.0), False


# ------------------------------------------------------------------ UI-TARS-1.5 (bytedance/UI-TARS codes/prompts.py GROUNDING @6b315cc)
UITARS_GROUNDING = ("You are a GUI agent. You are given a task and your action history, with screenshots. You need to perform "
                    "the next action to complete the task. \n\n## Output Format\n\nAction: ...\n\n\n## Action Space\n"
                    "click(start_box='<|box_start|>(x1,y1)<|box_end|>')\n\n## User Instruction\n{instruction}")


@register("uitars15")
class UITARS15(GenBase):
    max_new_tokens = 128

    def setup(self):
        set_proc_pixels(self.processor, 100 * 28 * 28, 16384 * 28 * 28)

    def resize(self, image):
        h, w = smart_resize(image.height, image.width, 28, 100 * 28 * 28, 16384 * 28 * 28)
        return image.resize((w, h))

    def messages(self, instruction, ctx):
        return [{"role": "user", "content": [{"type": "image"},
                                             {"type": "text", "text": UITARS_GROUNDING.format(instruction=instruction)}]}]

    def parse(self, text, ctx):  # absolute pixels on the smart-resized image (README_coordinates.md)
        t = text.replace("<point>", "(").replace("</point>", ")")
        m = re.search(r"\(\s*(-?\d+(?:\.\d+)?)\s*[, ]\s*(-?\d+(?:\.\d+)?)\s*\)", t)
        if not m:
            p = last_two_numbers(t)
            return ((p[0] / ctx["w"], p[1] / ctx["h"]), False) if p else ((-1.0, -1.0), False)
        return (float(m.group(1)) / ctx["w"], float(m.group(2)) / ctx["h"]), True


# ------------------------------------------------------------------ Holo2 (hcompai/hai-cookbook holo2/holo_2_localization_huggingface.ipynb)
HOLO2_SCHEMA = {"properties": {"x": {"description": "The x coordinate, normalized between 0 and 1000.", "maximum": 1000,
                                     "minimum": 0, "title": "X", "type": "integer"},
                               "y": {"description": "The y coordinate, normalized between 0 and 1000.", "maximum": 1000,
                                     "minimum": 0, "title": "Y", "type": "integer"}},
                "required": ["x", "y"], "title": "ClickCoordinates", "type": "object"}
HOLO2_PROMPT = ("Localize an element on the GUI image according to the provided target and output a click position.\n"
                f"     * You must output a valid JSON following the format: {HOLO2_SCHEMA}\n"
                "     Your target is:")


@register("holo2")
class Holo2(GenBase):
    max_new_tokens = 32
    chat_kwargs = {"thinking": False}

    def resize(self, image):
        from PIL import Image as _I
        h, w = smart_resize(image.height, image.width, 32, 65536, 16777216)
        return image.resize((w, h), resample=_I.Resampling.LANCZOS)

    def messages(self, instruction, ctx):
        return [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": f"{HOLO2_PROMPT}\n{instruction}"}]}]

    def parse(self, text, ctx):
        t = text.split("</think>")[-1].replace("<|im_end|>", "").strip()
        try:
            d = json.loads(t)
            return (d["x"] / 1000, d["y"] / 1000), True
        except Exception:
            p = last_two_numbers(t)
            return ((p[0] / 1000, p[1] / 1000), False) if p else ((-1.0, -1.0), False)


# ------------------------------------------------------------------ GUI-Owl-1.5 (X-PLUG/MobileAgent Mobile-Agent-v3.5/grounding_and_kb/eval_grounding_benchmarks.py)
@register("owl15")
class Owl15(GenBase):
    max_new_tokens = 512  # official 2048; the answer is a ~35-token tool call

    def setup(self):
        set_proc_pixels(self.processor, 196 * 32 * 32, 9800 * 32 * 32)

    def resize(self, image):
        h, w = smart_resize(image.height, image.width, 32, 196 * 32 * 32, 9800 * 32 * 32)
        return image.resize((w, h))

    def messages(self, instruction, ctx):
        return [{"role": "system", "content": [{"type": "text", "text": OWL15_SYSTEM}]},
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": instruction}]}]

    def parse(self, text, ctx):  # official: last "(x, y)" else last "[x, y]", normalized to 1000
        m = re.findall(r"\((\d+),\s*(\d+)\)", text) or re.findall(r"\[(\d+), (\d+)\]", text)
        if not m:
            return (0.0, 0.0), False
        x, y = map(int, m[-1])
        return (x / 1000, y / 1000), True


# ------------------------------------------------------------------ pointer-based (coordinate-free) baselines
GUIACTOR_SYSTEM = ("You are a GUI agent. Given a screenshot of the current GUI and a human instruction, your task is to locate "
                   "the screen element that corresponds to the instruction. You should output a PyAutoGUI action that performs a "
                   "click on the correct position. To indicate the click location, we will use some special tokens, which is used "
                   "to refer to a visual patch later. For example, you can output: pyautogui.click(<your_special_token_here>).")
GUIACTOR_STARTER = "<|im_start|>assistant<|recipient|>os\npyautogui.click(<|pointer_start|><|pointer_pad|><|pointer_end|>)"


def resize_area(image, area=5760000):  # GUI-Actor / GUI-AIMA eval: --resize_to_pixels 3200*1800, aspect preserved
    if image.width * image.height != area:
        r = (area / (image.width * image.height)) ** 0.5
        image = image.resize((int(image.width * r), int(image.height * r)))
    return image


class PointerBase:
    """Single prefill forward with the GUI-Actor prompt + placeholder; subclasses turn hidden states into a heatmap."""
    proc_max_pixels = None
    native = False  # True: only downscale to 5.76 MP, never upscale (ablation; official protocol always rescales)

    def __init__(self, ckpt):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.processor = AutoProcessor.from_pretrained(ckpt)
        if self.proc_max_pixels:
            set_proc_pixels(self.processor, 3136, self.proc_max_pixels)
        self.model = AutoModelForImageTextToText.from_pretrained(ckpt, dtype=torch.bfloat16,
                                                                 attn_implementation="sdpa").to("cuda").eval()
        self.tok = self.processor.tokenizer
        self.pad_id = self.tok.convert_tokens_to_ids("<|pointer_pad|>")
        self.start_id = self.tok.convert_tokens_to_ids("<|pointer_start|>")
        self.image_id = self.tok.convert_tokens_to_ids("<|image_pad|>")
        self.setup(ckpt)

    def setup(self, ckpt):
        pass

    def build(self, image, instruction):
        img = image if self.native and image.width * image.height <= 5760000 else resize_area(image)
        # qwen-vl-utils 0.0.8 process_vision_info: smart_resize(factor 28, min 4*28*28, max 16384*28*28) + PIL resize
        h, w = smart_resize(img.height, img.width, 28, 4 * 28 * 28, 16384 * 28 * 28)
        img = img.resize((w, h))
        text = (f"<|im_start|>system\n{GUIACTOR_SYSTEM}<|im_end|>\n<|im_start|>user\n"
                f"<|vision_start|><|image_pad|><|vision_end|>{instruction}<|im_end|>\n" + GUIACTOR_STARTER)
        inputs = self.processor(text=[text], images=[img], padding=True, return_tensors="pt")
        ctx = dict(n_input_tokens=int(inputs["input_ids"].shape[1]))
        return {k: v.to("cuda") for k, v in inputs.items()}, ctx

    def parse(self, text, ctx):
        p = json.loads(text)
        return (p[0], p[1]), True


@register("guiactor")
class GUIActor(PointerBase):
    def setup(self, ckpt):
        import glob
        import os
        from safetensors import safe_open
        from bl_pointer_ref import VisionHead_MultiPatch
        d = self.model.config.text_config.hidden_size
        self.head = VisionHead_MultiPatch(d, d)
        sd = {}
        for fn in glob.glob(os.path.join(ckpt, "*.safetensors")):
            with safe_open(fn, "pt") as f:
                for k in f.keys():
                    if k.startswith("multi_patch_pointer_head."):
                        sd[k[len("multi_patch_pointer_head."):]] = f.get_tensor(k)
        missing = self.head.load_state_dict(sd, strict=True)
        print("pointer head loaded", len(sd), "tensors", missing, flush=True)
        self.head = self.head.to("cuda", torch.bfloat16).eval()

    @torch.inference_mode()
    def run(self, inputs, ctx):
        from bl_pointer_ref import get_prediction_region_point
        out = self.model.model(**inputs, output_hidden_states=True, use_cache=False, return_dict=True)
        ids = inputs["input_ids"][0]
        dec = out.hidden_states[-1][0][ids == self.pad_id]
        enc = out.hidden_states[0][0][ids == self.image_id]
        attn, _ = self.head(enc, dec)
        merge = self.model.config.vision_config.spatial_merge_size
        _, nh, nw = (inputs["image_grid_thw"][0] // merge).tolist()
        _, region_points, _, _ = get_prediction_region_point(attn.float(), nw, nh, return_all_regions=True, rect_center=False)
        return json.dumps(list(region_points[0])), 0


@register("guiaima")
class GUIAIMA(PointerBase):
    proc_max_pixels = 14777616  # eval/screenSpot_pro.py --max_pixels default

    @torch.inference_mode()
    def run(self, inputs, ctx):
        import math
        import torch.nn.functional as F
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_multimodal_rotary_pos_emb, repeat_kv
        from bl_pointer_ref import get_prediction_region_point_max
        vlm = self.model.model
        ids = inputs["input_ids"][0]
        pos, _ = vlm.get_rope_index(inputs["input_ids"], inputs["mm_token_type_ids"], inputs["image_grid_thw"], None,
                                    None, inputs["attention_mask"])
        out = vlm(**inputs, output_hidden_states=True, use_cache=False, return_dict=True)
        hs = out.hidden_states
        lm = vlm.language_model
        visual = torch.nonzero(ids == self.image_id).squeeze(-1)
        target = torch.nonzero(ids == self.pad_id).squeeze(-1)
        q_end = torch.nonzero(ids == self.start_id).squeeze(-1)[0]
        query = torch.arange(visual[-1] + 1, q_end, device=ids.device)
        merged = torch.cat([query, target])
        cos, sin = lm.rotary_emb(hs[0], pos)
        seq = ids.shape[0]
        key_pos = torch.arange(seq, device=ids.device)
        causal = torch.where(key_pos[None, :] > merged[:, None], float("-inf"), 0.0)  # (Q', N)
        attns = []
        for li, layer in enumerate(lm.layers):
            sa = layer.self_attn
            x = layer.input_layernorm(hs[li])
            k = sa.k_proj(x).view(1, seq, -1, sa.head_dim).transpose(1, 2)
            q = sa.q_proj(x[:, merged]).view(1, len(merged), -1, sa.head_dim).transpose(1, 2)
            k = repeat_kv(k, sa.num_key_value_groups)
            sec = sa.config.rope_parameters["mrope_section"]
            k, _ = apply_multimodal_rotary_pos_emb(k, k.clone(), cos, sin, sec)
            q, _ = apply_multimodal_rotary_pos_emb(q, q.clone(), cos[:, :, merged], sin[:, :, merged], sec)
            s = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(sa.head_dim) + causal.to(q.dtype)
            a = F.softmax(s, dim=-1, dtype=torch.float32).to(q.dtype)[0]  # (H, Q', N)
            attns.append(a[:, :, visual])
        # query-token selection (query_topk=1, no kl / layer-wise weighting)
        layer_hs = torch.stack(hs[1:], 0)[:, 0]
        qh = F.normalize(layer_hs[:, query], dim=-1)
        vh = F.normalize(layer_hs[:, visual], dim=-1)
        agg = torch.einsum("lqd,lvd->lqv", qh, vh).sum(-1).sum(0)
        topq = torch.topk(agg, int(getattr(self.model.config, "query_topk", 1) or 1)).indices
        q_attn = torch.cat([a[:, topq, :] for a in attns], 0)          # (L*H, k, V)
        tgt = torch.cat([a[:, -1, :] for a in attns], 0)               # (L*H, V)
        w = q_attn.sum(dim=(-1, -2)).softmax(dim=-1)
        m = (w[:, None] * tgt).sum(0, keepdim=True)
        m = m / (m.sum(-1, keepdim=True) + 1e-8)
        merge = self.model.config.vision_config.spatial_merge_size
        _, nh, nw = (inputs["image_grid_thw"][0] // merge).tolist()
        _, region_points, _, _ = get_prediction_region_point_max(m.float(), nw, nh, return_all_regions=True, rect_center=False)
        return json.dumps(list(region_points[0])), 0


# ------------------------------------------------------------------ FocusLoop (ours): focus top-1, cw=0, tau=0.3, sum ranking
@register("focusloop")
class FocusLoop:
    """Same decoding as latency_bench.FocusLoopRunner / screenspot_pro_results.md headline setting.
    Use the model source bundled with this checkout."""
    protocol = "official_resize"  # always rescale to 5.76 MP (GUI-Actor eval protocol)

    def __init__(self, ckpt):
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training" / "source"))
        from transformers import AutoProcessor
        from modeling_joint_query import Qwen3VLJointQuery
        self.processor = AutoProcessor.from_pretrained(Path(ckpt), local_files_only=True)
        self.model = Qwen3VLJointQuery.from_pretrained(Path(ckpt), dtype=torch.bfloat16, attn_implementation="sdpa",
                                                       local_files_only=True).to("cuda").eval()
        self.lt = getattr(self.model.config, "latent_tokens", 1)

    def build(self, image, instruction):
        import eval_decode_tricks as E
        b, _ = E.prepare_image_input(self.processor, image, instruction, self.protocol, self.lt)
        ctx = dict(n_input_tokens=int(b["input_ids"].shape[1]))
        return {k: v.to(device="cuda", dtype=self.model.dtype) if k == "pixel_values" else v.to("cuda")
                for k, v in b.items()}, ctx

    @torch.inference_mode()
    def run(self, b, ctx):
        import eval_decode_tricks as E
        m = self.model
        m._actor_visual_features.clear(); m._actor_pre_merger_features.clear()
        ids = b["input_ids"]
        pos = (ids == m.config.action_token_id)[0].nonzero(as_tuple=False).flatten()
        out = m.model(input_ids=ids, attention_mask=b["attention_mask"], pixel_values=b["pixel_values"],
                      image_grid_thw=b["image_grid_thw"], mm_token_type_ids=b["mm_token_type_ids"],
                      use_cache=False, return_dict=True)
        patches = m._actor_visual_features.pop(); pre = m._actor_pre_merger_features.pop()
        query = out.last_hidden_state[0, pos]
        _, gh, gw = b["image_grid_thw"][0].tolist()
        merge = m.config.vision_config.spatial_merge_size
        mh, mw = gh // merge, gw // merge
        inv = m.model.visual.rotary_pos_emb.inv_freq
        cr = torch.arange(mh, device=inv.device, dtype=inv.dtype) * merge + (merge - 1) / 2.0
        cc = torch.arange(mw, device=inv.device, dtype=inv.dtype) * merge + (merge - 1) / 2.0
        rr, cc2 = torch.meshgrid(cr, cc, indexing="ij")
        c_rot = (torch.stack((rr.flatten(), cc2.flatten()), -1).unsqueeze(-1) * inv).flatten(1)
        c_rot = torch.cat((c_rot, c_rot), -1)
        coarse, q1, p1 = m.multi_patch_pointer_head.forward_loop1(patches, query, c_rot.cos(), c_rot.sin())
        sel = E.select_parents_focus_top1(coarse, mh, mw, max_parents=64)
        fr = torch.arange(gh, device=inv.device, dtype=inv.dtype).unsqueeze(1).expand(gh, gw)
        fr = fr.reshape(mh, merge, mw, merge).transpose(1, 2).reshape(mh * mw, merge * merge)
        fc = torch.arange(gw, device=inv.device, dtype=inv.dtype).unsqueeze(0).expand(gh, gw)
        fc = fc.reshape(mh, merge, mw, merge).transpose(1, 2).reshape(mh * mw, merge * merge)
        pre_g = pre.view(mh * mw, merge * merge, -1)
        coords = torch.stack((fr[sel].flatten(), fc[sel].flatten()), -1)
        f_rot = (coords.unsqueeze(-1) * inv).flatten(1); f_rot = torch.cat((f_rot, f_rot), -1)
        fine = m.multi_patch_pointer_head.forward_loop2(pre_g[sel], q1, p1[sel], f_rot.cos(), f_rot.sin())
        fine = fine.view(-1, merge * merge).float().cpu()
        item = dict(gh=gh, gw=gw, mh=mh, mw=mw, merge=merge, coarse_logits=coarse.float().cpu(),
                    sel_focus=sel.cpu(), fine_focus=fine)
        scores, g_h, g_w = E.reconstruct_fine_scores(item, parent_mode="focus", coarse_weight=0.0)
        regs = E.decode_regions_custom(scores, g_h, g_w, activation_threshold=0.3, rank_by="sum")
        return json.dumps(list(regs[0]["point"])), 0

    def parse(self, text, ctx):
        p = json.loads(text)
        return (p[0], p[1]), True


@register("guiactor_native")
class GUIActorNative(GUIActor):
    native = True


@register("guiaima_native")
class GUIAIMANative(GUIAIMA):
    native = True


@register("focusloop_native")
class FocusLoopNative(FocusLoop):
    """Same model and decoding; native resolution, only downscaled by the processor above 5.72 MP (never upscaled)."""
    protocol = "native_5.7m"


@register("uitars15_gd")
class UITARS15GroundingDoubao(UITARS15):
    """Current UI-TARS repo GROUNDING_DOUBAO prompt (point='<point>x1 y1</point>' format)."""
    def messages(self, instruction, ctx):
        from bl_prompts import UITARS_GROUNDING_DOUBAO
        return [{"role": "user", "content": [{"type": "image"},
                                             {"type": "text", "text": UITARS_GROUNDING_DOUBAO.format(instruction=instruction)}]}]


@register("uitars15_cu")
class UITARS15ComputerUseDoubao(UITARS15):
    """Current UI-TARS repo COMPUTER_USE_DOUBAO prompt (Thought + Action), language=English."""
    max_new_tokens = 512

    def messages(self, instruction, ctx):
        from bl_prompts import UITARS_COMPUTER_USE_DOUBAO
        txt = UITARS_COMPUTER_USE_DOUBAO.format(language="English", instruction=instruction)
        return [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": txt}]}]

    def parse(self, text, ctx):
        return super().parse(text.split("Action:")[-1], ctx)


@register("focusloop_8m3")
class FocusLoop8M3(FocusLoop):
    protocol = "resize_8.3m"


@register("focusloop_7m2")
class FocusLoop7M2(FocusLoop):
    protocol = "resize_7.2m"


@register("focusloop_clamp8m3")
class FocusLoopClamp8M3(FocusLoop):
    protocol = "clamp_5.76_8.3m"


@register("focusloop_gz")
class FocusLoopGatedZoom(FocusLoop):
    """Confidence-Gated Foveated Local Zoom:
    Stage-1 runs at 5.76 MP (official_resize, cw=0.0, tau=0.3, sum ranking).
    Only when Stage-1 top-1 region probability mass < gate_tau (15.6% of SSPro),
    a 36% native local window around Stage-1's predicted point is cropped and
    evaluated at 2.05 MP (~15.8 MP effective resolution, ~0.25s on GPU)."""
    gate_tau = 0.82
    crop_frac = 0.36
    crop_area = 2048000
    cw_zoom = 0.5

    def build(self, image, instruction):
        inputs, ctx = super().build(image, instruction)
        ctx["orig_pil"] = image
        return inputs, ctx

    def _fast_gpu_patchify(self, crop_pil):
        import numpy as np
        ip = self.processor.image_processor
        r = (self.crop_area / (crop_pil.width * crop_pil.height)) ** 0.5
        ps, ms, tp = ip.patch_size, ip.merge_size, ip.temporal_patch_size
        fac = ps * ms
        w = max(fac, int(round(crop_pil.width * r / fac)) * fac)
        h = max(fac, int(round(crop_pil.height * r / fac)) * fac)
        im = crop_pil.resize((w, h))
        arr = torch.from_numpy(np.asarray(im)).to(device="cuda", non_blocking=True).permute(2, 0, 1).float().div_(255.0)
        mean = torch.tensor(ip.image_mean, device="cuda").view(3, 1, 1)
        std = torch.tensor(ip.image_std, device="cuda").view(3, 1, 1)
        arr = (arr - mean) / std
        pv = arr.unsqueeze(0).expand(tp, 3, h, w).reshape(1, tp, 3, h // fac, ms, ps, w // fac, ms, ps)
        pv = pv.permute(0, 3, 6, 4, 7, 2, 1, 5, 8).reshape(-1, 3 * tp * ps * ps).to(dtype=self.model.dtype)
        thw = torch.tensor([[1, h // ps, w // ps]], device="cuda", dtype=torch.long)
        return pv, thw

    def _forward_item(self, ids, am, mm, pv, thw):
        import eval_decode_tricks as E
        m = self.model
        m._actor_visual_features.clear(); m._actor_pre_merger_features.clear()
        pos = (ids == m.config.action_token_id)[0].nonzero(as_tuple=False).flatten()
        out = m.model(input_ids=ids, attention_mask=am, pixel_values=pv,
                      image_grid_thw=thw, mm_token_type_ids=mm, use_cache=False, return_dict=True)
        patches = m._actor_visual_features.pop(); pre = m._actor_pre_merger_features.pop()
        query = out.last_hidden_state[0, pos]
        _, gh, gw = thw[0].tolist()
        merge = m.config.vision_config.spatial_merge_size
        mh, mw = gh // merge, gw // merge
        inv = m.model.visual.rotary_pos_emb.inv_freq
        cr = torch.arange(mh, device=inv.device, dtype=inv.dtype) * merge + (merge - 1) / 2.0
        cc = torch.arange(mw, device=inv.device, dtype=inv.dtype) * merge + (merge - 1) / 2.0
        rr, cc2 = torch.meshgrid(cr, cc, indexing="ij")
        c_rot = (torch.stack((rr.flatten(), cc2.flatten()), -1).unsqueeze(-1) * inv).flatten(1)
        c_rot = torch.cat((c_rot, c_rot), -1)
        coarse, q1, p1 = m.multi_patch_pointer_head.forward_loop1(patches, query, c_rot.cos(), c_rot.sin())
        sel = E.select_parents_focus_top1(coarse, mh, mw, max_parents=64)
        fr = torch.arange(gh, device=inv.device, dtype=inv.dtype).unsqueeze(1).expand(gh, gw)
        fr = fr.reshape(mh, merge, mw, merge).transpose(1, 2).reshape(mh * mw, merge * merge)
        fc = torch.arange(gw, device=inv.device, dtype=inv.dtype).unsqueeze(0).expand(gh, gw)
        fc = fc.reshape(mh, merge, mw, merge).transpose(1, 2).reshape(mh * mw, merge * merge)
        pre_g = pre.view(mh * mw, merge * merge, -1)
        coords = torch.stack((fr[sel].flatten(), fc[sel].flatten()), -1)
        f_rot = (coords.unsqueeze(-1) * inv).flatten(1); f_rot = torch.cat((f_rot, f_rot), -1)
        fine = m.multi_patch_pointer_head.forward_loop2(pre_g[sel], q1, p1[sel], f_rot.cos(), f_rot.sin())
        return dict(gh=gh, gw=gw, mh=mh, mw=mw, merge=merge, coarse_logits=coarse.float().cpu(),
                    sel_focus=sel.cpu(), fine_focus=fine.view(-1, merge * merge).float().cpu())

    @torch.inference_mode()
    def run(self, b, ctx):
        import eval_decode_tricks as E
        ids = b["input_ids"]
        it1 = self._forward_item(ids, b["attention_mask"], b["mm_token_type_ids"], b["pixel_values"], b["image_grid_thw"])
        sc1, gh1, gw1 = E.reconstruct_fine_scores(it1, parent_mode="focus", coarse_weight=0.0)
        r1 = E.decode_regions_custom(sc1, gh1, gw1, activation_threshold=0.3, rank_by="sum")[0]
        pt = list(r1["point"])
        if r1["mass"] < self.gate_tau:
            orig = ctx["orig_pil"]
            W, H = orig.width, orig.height
            cw_px = max(min(W, 640), min(W, int(round(W * self.crop_frac))))
            ch_px = max(min(H, 640), min(H, int(round(H * self.crop_frac))))
            x0 = max(0, min(W - cw_px, int(round(pt[0] * W - cw_px / 2.0))))
            y0 = max(0, min(H - ch_px, int(round(pt[1] * H - ch_px / 2.0))))
            crop = orig.crop((x0, y0, x0 + cw_px, y0 + ch_px))
            pv, thw = self._fast_gpu_patchify(crop)
            img_tok_id = self.model.config.image_token_id
            ids_1d = ids[0]
            img_pos = (ids_1d == img_tok_id).nonzero(as_tuple=False).flatten()
            pref, suff = ids_1d[:int(img_pos[0])], ids_1d[int(img_pos[-1]) + 1:]
            ni = int(thw.prod().item()) // (self.model.config.vision_config.spatial_merge_size ** 2)
            idz = torch.cat([pref, torch.full((ni,), img_tok_id, device="cuda", dtype=ids_1d.dtype), suff]).unsqueeze(0)
            itz = self._forward_item(idz, torch.ones_like(idz), (idz == img_tok_id).long(), pv, thw)
            scz, ghz, gwz = E.reconstruct_fine_scores(itz, parent_mode="focus", coarse_weight=self.cw_zoom)
            rz = E.decode_regions_custom(scz, ghz, gwz, activation_threshold=0.3, rank_by="sum")[0]
            pt = [(x0 + rz["point"][0] * cw_px) / W, (y0 + rz["point"][1] * ch_px) / H]
            ctx["n_input_tokens"] = int(ids.shape[1]) + int(idz.shape[1])
        return json.dumps(pt), 0

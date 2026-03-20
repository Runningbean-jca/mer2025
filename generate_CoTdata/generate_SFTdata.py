#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
generate_SFTdata_v3.py
针对 CoT 轨迹转换为 SFT 数据集的优化版本
"""

import json
import time
import requests
import re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
from tqdm import tqdm

# =========================================================
# API CONFIG
# =========================================================

BASE_URL = "https://api.nuwaflux.com"
API_KEY = "sk-JFEWkDW833MWwDqUq3uBol30aDRSLAHvr2f77MQdaWT6LtUx"
MODEL_NAME = "gemini-3.1-pro-preview"

MAX_WORKERS = 8
REQUEST_TIMEOUT = 120
RETRY = 5

# =========================================================
# PATHS
# =========================================================

INPUT_PATH = Path("output/G3P_generate_CoTdata.json")
OUTPUT_PATH = Path("output/SFTdata.json")

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# =========================================================
# GLOBAL LOCK
# =========================================================

write_lock = Lock()

# =========================================================
# PROMPT
# =========================================================

SYSTEM_PROMPT = """
You are an expert dataset engineer responsible for converting agent trajectories
into high-quality supervised fine-tuning (SFT) training samples.

Your task is to convert ONE Chain-of-Thought (CoT) trajectory from a
video emotion recognition agent into ONE SFT training example.

The SFT example must follow the Chain-of-Focus conversational format
used for training tool-using multimodal agents.

The purpose of this conversion is NOT to rewrite reasoning.
The purpose is ONLY to transform the trajectory into the correct
multi-turn conversation structure.

Therefore, the conversion must be extremely faithful to the original trajectory.

============================================================
OUTPUT FORMAT (STRICT JSON)
============================================================

You MUST output a valid JSON object with exactly two fields:

{
  "messages": [...],
  "videos": [...]
}

No explanations.
No markdown.
Only valid JSON.

============================================================
MESSAGES STRUCTURE
============================================================

The "messages" field must represent a multi-turn conversation.

The conversation must follow this pattern:

system
user
assistant
user
assistant
...
assistant

The assistant messages represent the agent reasoning steps.

============================================================
VIDEO TOKEN RULE
============================================================

Whenever the user message contains:

<video>

the dataset loader will attach the next video from the "videos" list.

Example:

videos[0] → first <video>
videos[1] → second <video>
videos[2] → third <video>

Therefore the number and order of <video> tokens must match
the order of items in the "videos" list.

============================================================
TOOL USAGE FORMAT
============================================================

When the trajectory step decision is:

decision = "search_evidence"

the assistant message MUST contain:

<think>...</think>
<tool_call>
{"name":"video_search_tool","arguments":{"query":"SEARCH_QUERY"}}
</tool_call>

The search_query must be placed EXACTLY as in the trajectory.

============================================================
FINAL ANSWER FORMAT
============================================================

The final assistant message must contain:

<think>...</think>
<answer>LABEL</answer>

LABEL must be exactly the final_answer from the trajectory.

============================================================
CRITICAL CONVERSION RULES
============================================================

RULE 1 — Preserve original reasoning

The reasoning text inside each step's "thought"
must be preserved as faithfully as possible.

Do NOT rewrite reasoning.

Do NOT summarize reasoning.

Do NOT paraphrase reasoning.

Only minimal editing is allowed if necessary to:

• remove clearly incorrect reasoning paths
• improve grammatical flow when merging steps
• connect reasoning naturally to the search query

Otherwise the wording must remain unchanged.

------------------------------------------------------------

RULE 2 — Preserve search_query EXACTLY

The search_query MUST NOT be rewritten.

Do NOT change wording.

Do NOT simplify.

Do NOT add emotion labels.

Use the exact search_query string from the trajectory.

------------------------------------------------------------

RULE 3 — Remove incorrect reasoning branches

Some trajectories contain incorrect intermediate conclusions
that were later corrected.

These incorrect branches must be removed.

Only keep the reasoning that leads to the correct final answer.

However, DO NOT mention corrections or verifiers.

The final reasoning should appear as a clean reasoning path.

------------------------------------------------------------

RULE 4 — Do NOT mention the verifier

The trajectory may contain verification feedback.

This information exists only to help identify incorrect reasoning.

The SFT example must NEVER mention:

• verifier
• feedback
• correction
• previous mistake

------------------------------------------------------------

RULE 5 — Preserve evidence-based reasoning

Reasoning should keep references to observed evidence such as:

• facial expressions
• gaze direction
• tone of voice
• posture
• actions

Do NOT remove these modality cues.

------------------------------------------------------------

RULE 6 — Use <video> correctly

Whenever a search step happens:

assistant → tool_call

The next message must be:

user → "<video>"

representing the newly retrieved clip.

------------------------------------------------------------

RULE 7 — Videos list

The "videos" list must contain:

videos[0] → original video
videos[1] → first cropped clip
videos[2] → second cropped clip
...

Use the filenames derived from:

video_name
cropped_clip_path

Only include the filenames, not full paths.


============================================================
CONVERSION GOAL
============================================================

The goal is to faithfully transform the trajectory into a
multi-turn agent conversation without altering the agent's
reasoning behavior.

The reasoning logic, search decisions, and search queries
must remain consistent with the original trajectory.

============================================================
EXAMPLES
============================================================

=====Example 1=====
Input(CoT trajectory data):
{"video_path": "/models/MER2025_2/train_data/sample_00000070.mp4", "video_name": "sample_00000070.mp4", "steps": [{"step_id": 0, "understanding_summary": "", "thought": "The video is very short (approx 2 seconds) and features a close-up of a man speaking. The subtitles indicate he is asking '难道你没有结过婚' (Don't tell me you haven't been married / Have you never been married?). The semantic content suggests surprise or disbelief. However, his facial expression appears subdued, with slightly furrowed brows and a serious demeanor, which could imply worry, sadness, or a neutral state. The lighting is dim and warm. To distinguish between 'surprise' (suggested by text), 'neutral' (suggested by low arousal), and 'worried'/'sad' (suggested by the furrowed brows and somber tone), I need to examine the facial micro-expressions more closely, specifically looking for eye widening or mouth corner movements.", "decision": "search_evidence", "search_query": "The man's face as he speaks, specifically focusing on the movement of his eyebrows and eyes during the question.", "temporal_grounding": [[1.0304, 1.7456, 0.7715]], "selected_window": [1.0304, 1.7456], "cropped_clip_path": "/archive/public_data/MER2025_2/crop_video/sample_00000070/step_00_1.03_1.75.mp4", "proposed_answer": null, "verification": null, "timestamp": 1770482587.262998}, {"step_id": 1, "understanding_summary": "", "thought": "The user has provided a short video where a man asks '难道你没有结过婚' (Have you never been married?). The semantic content suggests surprise or disbelief, but the visual and auditory cues are subdued, somber, and low-arousal. The man has furrowed brows (AU4) and a serious demeanor. I have observed the end of the sentence in the previous step, where his expression remains serious and he looks slightly up. To distinguish between 'worried' (suggested by the knitted brows and concern), 'sad' (suggested by the low tone and downward gaze), and 'neutral' (suggested by the lack of high-intensity movement), I want to observe the onset of his expression. Specifically, I want to see if the furrowed brow is a reaction to the thought or a baseline state, and how his gaze shifts from the beginning to the end. Observing the first half of the video will help clarify the emotional trajectory.", "decision": "search_evidence", "search_query": "The man's face during the first second of the video, specifically focusing on his gaze shift and the onset of his brow furrowing as he starts speaking.", "temporal_grounding": [[1.6069, 2.0, 0.6336]], "selected_window": [1.6069, 2.0], "cropped_clip_path": "/archive/public_data/MER2025_2/crop_video/sample_00000070/step_01_1.61_2.00.mp4", "proposed_answer": null, "verification": null, "timestamp": 1770482640.1191196}, {"step_id": 2, "understanding_summary": "", "thought": "The user has provided a video where a man asks '难道你没有结过婚' (Don't tell me you haven't been married?). The semantic content strongly suggests disbelief or surprise (counter-expectation). Visually, the man's brows are furrowed (AU4) and his expression is serious and somber, which could be interpreted as 'worried' or 'sad'. However, the furrowed brow in the context of a 'Don't tell me...' question is often a sign of cognitive dissonance or disbelief (confusion-surprise) rather than anxiety (worry) or grief (sadness). The audio is low and serious, fitting a subdued reaction of disbelief. Given the strong linguistic marker for surprise/disbelief ('Nan dao'), I conclude the emotion is surprise, manifested as a serious realization.", "decision": "answer", "search_query": null, "temporal_grounding": null, "selected_window": null, "cropped_clip_path": null, "proposed_answer": "surprise", "verification": {"answer_correctness": "Incorrect", "signal": {"severity": 2, "failure_mode": "reasoning_logic", "missing_evidence_types": ["voice", "face"]}, "judge_notes": "The reasoning chain correctly identifies the visual and auditory cues as \"subdued,\" \"somber,\" and \"low-arousal,\" and explicitly considers \"sad\" as a candidate. However, the final decision overrides these strong non-verbal signals in favor of the semantic implication of the text (\"Don't tell me...\"), which often signals surprise grammatically. This is a logic error: in multimodal emotion recognition, the emotional delivery (prosody and affect) typically supersedes the literal or grammatical meaning of the words when they conflict.", "feedback": "Incorrect. The reasoning correctly notes the somber and low-arousal cues but incorrectly prioritizes the grammatical structure of the text over the actual emotional delivery. When the vocal tone and facial expression are melancholic and subdued, you should weigh these non-verbal signals more heavily than the semantic implication of a rhetorical question."}, "timestamp": 1770482742.615162}, {"step_id": 3, "understanding_summary": "", "thought": "The previous answer 'surprise' was rejected because it prioritized the text's rhetorical structure over the actual emotional delivery. The verifier explicitly described the vocal tone and facial expression as 'melancholic and subdued'. Re-examining the video, the man's behavior—low arousal, soft and flat voice, furrowed brows, and a heavy, serious demeanor—aligns perfectly with this description. 'Melancholic' is a strong synonym for sadness. Unlike 'worried', which typically involves active anxiety or tension, the observed cues are passive and resigned. Unlike 'neutral', there is a distinct negative valence (melancholy). Therefore, the non-verbal evidence supports 'sad' as the correct label.", "decision": "answer", "search_query": null, "temporal_grounding": null, "selected_window": null, "cropped_clip_path": null, "proposed_answer": "sad", "verification": {"answer_correctness": "Correct", "signal": {"severity": 1, "failure_mode": "other", "missing_evidence_types": []}, "judge_notes": "The reasoning initially leaned towards a label associated with the linguistic construction of the question, which is a common pitfall when text and tone diverge. However, the final step correctly re-evaluated the evidence, prioritizing the low arousal, flat vocal pitch, and \"melancholic\" facial cues. This adjustment allowed for a correct identification of the emotional state despite the counter-intuitive semantic content.", "feedback": "Correct. The reasoning successfully prioritized the somber vocal tone and resigned facial expression over the potentially misleading semantic structure of the question. In future instances where text and delivery diverge, continue to weigh non-verbal arousal and valence cues more heavily than linguistic expectations."}, "timestamp": 1770482838.2471972}], "final_answer": "sad", "answer_step_id": 3, "meta": {"pipeline": "video_direct_controller_v1"}, "created_at": 1770482560.3976228}

Output(SFT data):
{
  "messages": [
    {
      "role": "system",
      "content": "You are a helpful assistant.\n\n# Tools\nYou should call tools whenever additional visual evidence is needed to make a reliable decision.\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"type\":\"function\",\"function\":{\"name\":\"video_search_tool\",\"description\":\"Retrieve a relevant temporal clip from a video based on a natural language query describing observable visual evidence.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"query\":{\"type\":\"string\",\"description\":\"A description of the video moment to inspect.\"}},\"required\":[\"query\"]}}}\n</tools>\n\nFor the function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>"
},
{
      "role": "user",
      "content": "<video> Predict the emotion expressed in this video. The label must be one of the predefined emotion categories: [neutral, happy, sad, worried, angry, surprise]. Answer with the label directly. Think in the mind first, and then decide whether to call tools one or more times OR provide final answer. Format strictly as: <think>...</think> <tool_call>...</tool_call> (if tools are needed) OR <answer>...</answer> (if no tools needed) ."
    },
    {
      "role": "assistant",
      "content": "<think> The video is very short (about two seconds) and shows a man speaking. The subtitle indicates he asks “难道你没有结过婚” (“Have you never been married?”). The semantic meaning suggests disbelief or surprise. However, his facial expression appears subdued with slightly furrowed brows and a serious demeanor. These cues could indicate worry, sadness, or a neutral state rather than an energetic surprise. To determine the emotion more reliably, I need to examine his facial micro-expressions closely, particularly the movement of his eyebrows and eyes while he asks the question. </think>\n<tool_call>\n{\"name\": \"video_search_tool\", \"arguments\": {\"query\": \"The man's face as he speaks, focusing on the movement of his eyebrows and eyes during the question.\"}}\n</tool_call>"
    },
    {
      "role": "user",
      "content": "<video>\nThink in the mind first, and then decide whether to call tools one or more times OR provide final answer. Format strictly as: <think>...</think> <tool_call>...</tool_call> (if tools are needed) OR <answer>...</answer> (if no tools needed) ."
    },
    {
      "role": "assistant",
      "content": "<think> The retrieved clip shows the man speaking with furrowed brows and a serious, low-energy demeanor. His expression remains subdued and the tone of his speech is soft and flat. This still leaves ambiguity between worried, sad, and neutral. To resolve this, I need to check the beginning of the utterance to see whether the furrowed brow appears suddenly as a reaction or whether it is present throughout the entire expression. Observing the onset of his facial expression will clarify the emotional trajectory. </think>\n<tool_call>\n{\"name\": \"video_search_tool\", \"arguments\": {\"query\": \"The man's face during the first second of the video, focusing on his gaze shift and the onset of his brow furrowing as he begins speaking.\"}}\n</tool_call>"
    },
    {
      "role": "user",
      "content": "<video>\nThink in the mind first, and then decide whether to call tools one or more times OR provide final answer. Format strictly as: <think>...</think> <tool_call>...</tool_call> (if tools are needed) OR <answer>...</answer> (if no tools needed) ."
    },
    {
      "role": "assistant",
      "content": "<think> In this clip, the man's brows are already furrowed from the start and his expression remains heavy and subdued throughout the utterance. His vocal delivery is soft and flat, without energetic pitch changes. Although the sentence structure might suggest surprise, the emotional delivery is clearly low-arousal and melancholic. The lack of tension rules out worry, and the consistent negative valence distinguishes it from neutral. The combination of low vocal energy, furrowed brows, and resigned demeanor indicates sadness. </think>\n<answer>sad</answer>"
    }
  ],
  "videos": [
    "sample_00000070.mp4",
    "step_00_1.03_1.75.mp4",
    "step_01_1.61_2.00.mp4"
  ]
}

=====Example 2=====
Input(CoT trajectory data):
{"video_path": "/models/MER2025_2/train_data/sample_00000074.mp4", "video_name": "sample_00000074.mp4", "steps": [{"step_id": 0, "understanding_summary": "", "thought": "The video shows a man in a dark environment, wearing a cap, holding a phone to his ear, and looking down. There is an audible sigh. The visual cues (downcast eyes, dark lighting) and auditory cue (sigh) suggest a negative emotion like sadness or worry. To distinguish between these and confirm the facial expression details, I will request a focused clip of this specific action.", "decision": "search_evidence", "search_query": "A man wearing a cap looks down and sighs while holding a phone to his ear", "temporal_grounding": [[0.6824, 1.8327, 0.7788]], "selected_window": [0.6824, 1.8327], "cropped_clip_path": "/archive/public_data/MER2025_2/crop_video/sample_00000074/step_00_0.68_1.83.mp4", "proposed_answer": null, "verification": null, "timestamp": 1770482933.493954}, {"step_id": 1, "understanding_summary": "", "thought": "The video shows a man in a dark setting, looking down with a somber expression and releasing a heavy, audible sigh. The visual cues of downcast eyes and slumped posture, combined with the auditory cue of a deep sigh, strongly suggest low-energy negative affect. This aligns best with sadness (resignation, despair) rather than worry (which typically involves more tension or anxiety) or neutrality. The evidence is consistent and sufficient.", "decision": "answer", "search_query": null, "temporal_grounding": null, "selected_window": null, "cropped_clip_path": null, "proposed_answer": "sad", "verification": {"answer_correctness": "Correct", "signal": {"severity": 1, "failure_mode": "other", "missing_evidence_types": ["temporal_coverage"]}, "judge_notes": "The reasoning correctly identified the key multimodal event: a deep audible sigh accompanied by downcast eyes and a slumped posture. The analysis logically differentiated this low-energy state from worry or neutrality by noting the lack of tension. The evidence collection was targeted and effective, capturing the most salient moment. While the analysis was brief, it was sufficient for this clear-cut example.", "feedback": "Correct. The reasoning accurately links the heavy sigh and downcast gaze to a low-energy negative state, distinguishing it well from high-arousal emotions. For even greater certainty, checking the facial expression stability in the seconds after the sigh would confirm the persistence of the emotional state."}, "timestamp": 1770482964.2464762}], "final_answer": "sad", "answer_step_id": 1, "meta": {"pipeline": "video_direct_controller_v1"}, "created_at": 1770482900.2633524}

Output(SFT data):
{
  "messages": [
    {
      "role": "system",
      "content": "You are a helpful assistant.\n\n# Tools\nYou should call tools whenever additional visual evidence is needed to make a reliable decision.\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"type\":\"function\",\"function\":{\"name\":\"video_search_tool\",\"description\":\"Retrieve a relevant temporal clip from a video based on a natural language query describing observable visual evidence.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"query\":{\"type\":\"string\",\"description\":\"A description of the video moment to inspect.\"}},\"required\":[\"query\"]}}}\n</tools>\n\nFor the function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>"
    },
    {
      "role": "user",
      "content": "<video> Predict the emotion expressed in this video. The label must be one of the predefined emotion categories: [neutral, happy, sad, worried, angry, surprise]. Answer with the label directly. Think in the mind first, and then decide whether to call tools one or more times OR provide final answer. Format strictly as: <think>...</think> <tool_call>...</tool_call> (if tools are needed) OR <answer>...</answer> (if no tools needed)."
    },
    {
      "role": "assistant",
      "content": "<think> The video shows a man in a dark environment wearing a cap and holding a phone to his ear. He looks downward and releases an audible sigh. The combination of downcast eyes, dim lighting, and the sigh suggests a negative emotional state, possibly sadness or worry. To better evaluate the facial expression and confirm what is happening during the sigh, I should inspect the moment where he looks down and exhales. </think>\n<tool_call>\n{\"name\": \"video_search_tool\", \"arguments\": {\"query\": \"A man wearing a cap looks down and sighs while holding a phone to his ear.\"}}\n</tool_call>"
    },
    {
      "role": "user",
      "content": "<video>\nThink in the mind first, and then decide whether to call tools one or more times OR provide final answer. Format strictly as: <think>...</think> <tool_call>...</tool_call> (if tools are needed) OR <answer>...</answer> (if no tools needed)."
    },
    {
      "role": "assistant",
      "content": "<think> In this clip, the man maintains downcast eyes and a slumped posture while holding the phone. He releases a deep and heavy sigh. His facial expression appears somber and low in energy. These cues indicate low-arousal negative affect. Unlike worry, which often involves tension or anxious alertness, his demeanor appears passive and resigned. The absence of visible tension and the presence of a heavy sigh align more closely with sadness than with worry or neutrality. Therefore the emotion expressed is sadness. </think>\n<answer>sad</answer>"
    }
  ],
  "videos": [
    "sample_00000074.mp4",
    "step_00_0.68_1.83.mp4"
  ]
}

=====Example 3=====
Input(CoT trajectory data):
{"video_path": "/models/MER2025_2/train_data/sample_00000090.mp4", "video_name": "sample_00000090.mp4", "steps": [{"step_id": 0, "understanding_summary": "", "thought": "The video shows a man speaking with a relaxed posture. He begins by looking down and then looks up with a distinct smile and raised eyebrows. The audio contains a sentence in Chinese ('怎么今儿 净说这丧气话呀', meaning 'Why are you saying such depressing things today?'), delivered with a light, rising intonation that sounds conversational and amused rather than angry, sad, or worried. The visual evidence of the smile and the auditory evidence of the light tone strongly suggest a positive or amused state, fitting the 'happy' label better than 'neutral' (which would imply a lack of expression) or the negative labels. The video is short and the subject's face is clearly visible, so no further searching is required.", "decision": "answer", "search_query": null, "temporal_grounding": null, "selected_window": null, "cropped_clip_path": null, "proposed_answer": "happy", "verification": {"answer_correctness": "Incorrect", "signal": {"severity": 2, "failure_mode": "evidence_mismatch", "missing_evidence_types": ["face", "interaction"]}, "judge_notes": "The reasoning correctly identifies the raised eyebrows and smile but misinterprets them as signs of amusement or happiness. It fails to integrate the verbal content—a question challenging someone else's 'depressing' words—which suggests a reaction to a contradiction or unexpected input rather than a simple positive state. The analysis overlooks how the sudden gaze shift and eyebrow raise function as a reactive signal.", "feedback": "Incorrect. The reasoning misinterprets the facial cues and verbal question as signs of amusement, overlooking the reactive quality of the expression. Re-evaluate the eyebrow movement and the content of the question to determine if the subject is responding to a contradiction or new information rather than expressing a general positive mood."}, "timestamp": 1770483274.974755}, {"step_id": 1, "understanding_summary": "", "thought": "The previous attempt to label the emotion as 'happy' was rejected by the verifier, which highlighted that the expression is 'reactive' and involves responding to a 'contradiction or new information'. Re-examining the video, the subject's behavior at 00:01—looking up suddenly with significantly raised eyebrows and a questioning tilt of the head—aligns with a reaction to something unexpected. The verbal content ('Why are you saying such depressing things today?') suggests the speaker is taken aback by the other person's behavior, which contradicts the current context or expectation. This cognitive appraisal of unexpectedness and the visual cue of raised eyebrows are characteristic of 'surprise'. The smile observed earlier is likely an expression of incredulity or a scoff rather than genuine happiness. Therefore, the evidence points towards 'surprise'.", "decision": "answer", "search_query": null, "temporal_grounding": null, "selected_window": null, "cropped_clip_path": null, "proposed_answer": "surprise", "verification": {"answer_correctness": "Correct", "signal": {"severity": 1, "failure_mode": "other", "missing_evidence_types": []}, "judge_notes": "The reasoning effectively corrects the initial misinterpretation by focusing on the reactive nature of the expression. It correctly identifies the raised eyebrows, the sudden head movement, and the questioning semantic content as evidence of a reaction to unexpected stimuli, rather than simple happiness. The integration of visual dynamics with the spoken text is sound and leads to the correct conclusion.", "feedback": "Correct. The reasoning successfully distinguishes the emotion by linking the sudden facial changes and questioning tone to a reaction to unexpected information. Continue to verify whether ambiguous facial cues (like smiles) represent genuine affect or reactive states by cross-referencing with the semantic meaning of the speech."}, "timestamp": 1770483324.2608547}], "final_answer": "surprise", "answer_step_id": 1, "meta": {"pipeline": "video_direct_controller_v1"}, "created_at": 1770483236.5992086}

Output(SFT data):
{
  "messages": [
    {
      "role": "system",
      "content": "You are a helpful assistant.\n\n# Tools\nYou should call tools whenever additional visual evidence is needed to make a reliable decision.\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"type\":\"function\",\"function\":{\"name\":\"video_search_tool\",\"description\":\"Retrieve a relevant temporal clip from a video based on a natural language query describing observable visual evidence.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"query\":{\"type\":\"string\",\"description\":\"A description of the video moment to inspect.\"}},\"required\":[\"query\"]}}}\n</tools>\n\nFor the function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>"
    },
    {
      "role": "user",
      "content": "<video> Predict the emotion expressed in this video. The label must be one of the predefined emotion categories: [neutral, happy, sad, worried, angry, surprise]. Answer with the label directly. Think in the mind first, and then decide whether to call tools one or more times OR provide final answer. Format strictly as: <think>...</think> <tool_call>...</tool_call> (if tools are needed) OR <answer>...</answer> (if no tools needed)."
    },
    {
      "role": "assistant",
      "content": "<think> The video shows a man speaking while initially looking downward. He then suddenly looks up with raised eyebrows and a questioning facial expression. He says “怎么今儿 净说这丧气话呀” (“Why are you saying such depressing things today?”). The upward gaze shift and raised eyebrows indicate a reaction to something unexpected. Although a slight smile is visible, it appears fleeting and resembles incredulity rather than genuine happiness. The verbal content also suggests that the speaker is responding to something surprising or contradictory said by another person. This sudden facial reaction combined with the questioning tone indicates a moment of surprise rather than happiness or neutrality. </think>\n<answer>surprise</answer>"
    }
  ],
  "videos": [
    "sample_00000090.mp4"
  ]
}

Now convert the following trajectory into one SFT sample.
"""



# =========================================================
# UTILS
# =========================================================

def extract_json(text):
    """
    从 LLM 返回的文本中提取 JSON 部分。
    解决 Markdown 标签和前后解释性文字导致的解析失败。
    """
    try:
        # 尝试寻找最外层的花括号
        match = re.search(r'(\{.*\}).*', text, re.DOTALL)
        if match:
            json_str = match.group(1)
            # 移除可能的 markdown 标记
            json_str = json_str.replace("```json", "").replace("```", "").strip()
            return json_str
    except Exception:
        pass
    return text


def call_llm(prompt: str):
    url = f"{BASE_URL}/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.0,
    }

    for attempt in range(RETRY):
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=REQUEST_TIMEOUT)
            r.raise_for_status()
            data = r.json()
            return data["choices"][0]["message"]["content"]
        except Exception as e:
            if attempt == RETRY - 1:
                raise e
            time.sleep(2 ** attempt)


# =========================================================
# LOAD PROCESSED (中断恢复关键)
# =========================================================

def load_processed():
    """
    通过读取输出文件，对比 videos[0] 来判断已处理的视频
    """
    processed = set()
    if not OUTPUT_PATH.exists():
        return processed

    try:
        content = OUTPUT_PATH.read_text(encoding='utf-8').strip()
        if not content:
            return processed

        # 处理生成的 JSON 片段（去掉末尾逗号并包裹成数组进行解析）
        if content.endswith(','):
            content = content[:-1]

        # 尝试解析
        data = json.loads(f"[{content}]")
        for item in data:
            if "videos" in item and len(item["videos"]) > 0:
                processed.add(item["videos"][0])
    except Exception as e:
        # 如果文件损坏严重，尝试用正则兜底匹配视频名
        print(f"[Init] Warning: JSON parsing of output file failed, using regex fallback.")
        content = OUTPUT_PATH.read_text(encoding='utf-8')
        video_names = re.findall(r'"videos":\s*\[\s*"([^"]+)"', content)
        processed.update(video_names)

    return processed


# =========================================================
# PROCESS ONE TRAJECTORY
# =========================================================

def process_traj(traj):
    video_name = traj["video_name"]

    prompt = (
            "Convert this CoT trajectory into an SFT dataset sample:\n\n"
            + json.dumps(traj, ensure_ascii=False, indent=2)
    )

    raw_result = call_llm(prompt)
    clean_result = extract_json(raw_result)

    try:
        obj = json.loads(clean_result)
        # 检查必要字段
        if "messages" not in obj or "videos" not in obj:
            raise ValueError("Missing essential JSON fields 'messages' or 'videos'")
        return obj
    except Exception as e:
        # 抛出异常供主循环捕捉打印
        raise RuntimeError(f"JSON Parse Error: {str(e)} | Raw snippet: {raw_result[:100]}...")


# =========================================================
# MAIN
# =========================================================

def main():
    print("[1/3] Loading input and checking progress...")
    processed_videos = load_processed()

    all_trajectories = []
    with INPUT_PATH.open(encoding='utf-8') as f:
        for line in f:
            if line.strip():
                try:
                    traj = json.loads(line)
                    if traj["video_name"] not in processed_videos:
                        all_trajectories.append(traj)
                except:
                    continue

    total_tasks = len(all_trajectories)
    print(f"[2/3] Total: {total_tasks + len(processed_videos)}, Remaining: {total_tasks}")

    if total_tasks == 0:
        print("All videos processed. Task complete.")
        return

    print("[3/3] Starting worker pool...")

    # 使用 tqdm 显示进度
    pbar = tqdm(total=total_tasks, desc="Generating SFT Data")

    success_count = 0
    fail_count = 0

    with ThreadPoolExecutor(MAX_WORKERS) as executor:
        future_to_video = {
            executor.submit(process_traj, traj): traj["video_name"]
            for traj in all_trajectories
        }

        for future in as_completed(future_to_video):
            video_name = future_to_video[future]
            try:
                result = future.result()

                with write_lock:
                    with OUTPUT_PATH.open("a", encoding='utf-8') as f:
                        json.dump(result, f, ensure_ascii=False, indent=2)
                        f.write(",\n")

                success_count += 1
            except Exception as e:
                # 捕获所有推理失败和解析错误，并在终端输出
                tqdm.write(f"FAILED: {video_name} | {str(e)}")
                fail_count += 1

            pbar.update(1)
            pbar.set_postfix({"Success": success_count, "Fail": fail_count})

    pbar.close()
    print(f"\nProcessing finished. Success: {success_count}, Fail: {fail_count}")


if __name__ == "__main__":
    main()

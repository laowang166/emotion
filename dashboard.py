"""Local Streamlit dashboard for monitoring anonymous JSONL analysis output."""

from __future__ import annotations

import hashlib
import io
import uuid
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

import streamlit as st
from streamlit.components.v1 import declare_component

from classroom_emotion.config import load_config
from classroom_emotion.import_data import (
    CsvFieldMapping,
    ImportValidationError,
    SessionUploadStore,
    parse_records,
    preview_csv_headers,
    write_records_jsonl,
)
from classroom_emotion.timeline import clamp_playback_time, records_at_time
from classroom_emotion.video_analysis import analyze_uploaded_video
from classroom_emotion.video_tasks import VideoAnalysisTask, VideoTaskManager

_video_time_sync = declare_component(
    "video_time_sync",
    path=str(Path(__file__).parent / "dashboard_components" / "video_time_sync"),
)

CAMERA_INPUT = load_config("configs/default.yaml").input
LIVE_STATE_VERIFY_DISPLAY_SECONDS = 3.0
OPENVINO_EMOTION_MODEL = Path("models/weights/hsemotion_openvino.xml")
DEFAULT_EMOTION_MODEL = (
    str(OPENVINO_EMOTION_MODEL)
    if OPENVINO_EMOTION_MODEL.is_file()
    and OPENVINO_EMOTION_MODEL.with_suffix(".bin").is_file()
    else "models/weights/hsemotion.onnx"
)

TEXT = {
    "zh": {
        "sidebar_eyebrow": "本机监控",
        "sidebar_title": "数据源",
        "language": "语言 / Language",
        "path": "JSONL 结果文件",
        "path_help": "填写 analyze 命令中 --output 指定的路径。相对路径以项目根目录为准。",
        "import_title": "导入数据或课堂资料",
        "import_upload": "选择文件",
        "import_help": "JSONL 可直接使用；CSV 需映射字段；文档仅归档保存，不参与统计。",
        "import_mapping": "CSV 字段映射",
        "import_track": "学生 ID 列",
        "import_time": "视频时间列（秒）",
        "import_state": "状态列",
        "import_frame": "帧号列",
        "import_no_frame": "不提供（自动编号）",
        "import_use": "导入并使用这些数据",
        "import_ready": "已验证 {records} 条记录，跳过 {skipped} 条。",
        "import_archived": "资料已归档：{name}",
        "import_invalid": "导入失败：{error}",
        "import_active": "摄像头分析运行时不能导入文件。",
        "video_import_title": "视频分析与回放",
        "video_import_upload": "选择课堂视频",
        "video_import_help": "视频在后台完整分析；暂停或拖动播放不会改变分析结果。",
        "video_preview": "视频预览",
        "video_start": "开始分析视频",
        "video_running": "正在分析：第 {frame}/{total} 帧，媒体时间 {time:.1f} 秒",
        "video_failed": "视频分析失败：{error}",
        "video_cancel": "取消分析",
        "video_cancelled": "视频分析已取消。",
        "video_completed": "视频分析完成，共 {frames} 帧、{observations} 条记录。",
        "video_time": "查看视频时刻（秒）",
        "video_use_results": "使用此视频结果",
        "refresh": "自动刷新",
        "refresh_option": "每 {seconds} 秒",
        "privacy": "画面发送至服务器分析，不保存原始画面；人脸预览停止后清除。",
        "title": "课堂状态看板",
        "mapping_title": "线索说明与判断边界",
        "mapping_rows": [
            "系统输出面部表情模型概率和有限的面部/头部线索，不直接测量学习状态。",
            "观察结果是启发式线索，需结合课堂任务、互动或作答核实。",
            "系统不能据此判断是否听懂、专注、认知负荷或实际使用手机；证据不足时保留“证据不足”。",
        ],
        "mapping_temporal": (
            "时序规则：3 秒滑动窗口对情绪概率取均值，至少 4 条有效观测；"
            "新状态需连续稳定 1.2 秒才切换。"
        ),
        "recent_write": "近期有写入",
        "no_recent_write": "历史结果 · 暂无新写入",
        "updated": "最近更新",
        "missing_file": "尚未找到结果文件：{path}。请先运行 analyze 命令并确认 --output 路径。",
        "read_error": "无法读取结果文件：{error}",
        "empty_file": "结果文件已创建，等待可用的人脸观测记录。",
        "tracks": "文件学生 ID 数",
        "observations": "文件观测数",
        "video_time": "视频时间",
        "latest_frame": "最新帧",
        "seconds": "秒",
        "skipped": "跳过了 {count} 行无效或尚未写完的 JSONL 记录。",
        "state_distribution": "当前教学观察分布",
        "track_states": "各学生 ID 最近观察",
        "track_filter": "筛选学生 ID",
        "track_filter_all": "全部",
        "track_filter_candidate": "可用线索",
        "track_filter_unknown": "证据不足",
        "no_tracks_for_filter": "当前筛选条件下没有学生 ID。",
        "track_id": "学生 ID",
        "state": "状态",
        "visual_evidence": "线索说明",
        "secondary_state": "次要观察",
        "no_secondary_state": "无",
        "unavailable_load": "无法判断",
        "cognitive_load": "认知负荷",
        "teacher_advice": "教学支持建议",
        "assessment_title": "教学支持提示",
        "observation_count": "观测次数",
        "eye_closed_cue": "闭眼线索",
        "frown_cue": "皱眉线索",
        "head_pose_angles": "头部姿态角（Pitch/Yaw/Roll）",
        "facial_cues_title": "面部动作线索",
        "cue_unavailable": "未测得",
        "cue_triggered": "线索触发",
        "cue_below_threshold": "未达阈值",
        "timestamp": "时间（秒）",
        "emotion_trend": "面部表情模型概率（不代表学习状态）",
        "recent_observations": "最近观测",
        "records_title": "课堂观察记录",
        "record_category": "记录分类",
        "record_classroom": "课堂线索",
        "record_attention": "低头/分心线索",
        "record_insufficient": "证据不足",
        "record_details": "查看线索与建议",
        "record_time": "{seconds:.1f} 秒 · 第 {frame} 帧",
        "record_empty": "当前分类下暂无观察记录。",
        "record_track_note": "学生 ID 仅在本次分析中有效，不代表已验证身份或学校学号。",
        "frame": "帧",
        "unknown": "未分类",
        "disclaimer": (
            "状态仅为视觉线索，不代表真实心理、认知负荷或学习表现，需结合课堂观察核实。"
        ),
        "source": "数据文件",
        "state_count": "学生 ID 数",
        "camera_title": "实时摄像头",
        "live_records_title": "实时学生记录",
        "live_student_id": "学生 ID",
        "live_state": "当前状态",
        "live_sampling": "采集中",
        "live_records_empty": "暂无学生记录",
        "live_records_note": "会话内匿名 ID；人脸预览停止后清除，不保存视频。",
        "results_waiting": "暂无分析结果",
        "live_face_alt": "匿名学生 ID 的人脸预览",
        "menu_title": "设置",
        "save_settings": "保存设置",
        "settings_saved": "设置已保存并生效。",
        "settings_pending": "有未保存的更改",
        "settings_clean": "已保存，无更改",
        "discard_settings": "放弃更改",
        "task_summary": "本次任务主要状态",
        "task_samples": "观察记录",
        "task_span": "观察时间范围",
        "task_share": "记录占比",
        "task_trend": "本次任务状态趋势",
        "task_time": "任务时间（秒）",
        "task_distribution": "本次任务状态占比",
        "class_task": "本次任务",
        "class_recording": "录制中",
        "class_students": "本次任务学生数",
        "class_samples": "全班观察记录",
        "class_trend": "课堂状态占比趋势",
        "refresh_help": "看板数据的更新间隔，不影响摄像头采集帧率。",
        "detector_type_help": "选择人脸检测算法，切换时会同步更新默认模型路径。",
        "device_help": "选择运行模型的设备；GPU 需要兼容的显卡和驱动。",
        "detector_model_help": "人脸检测模型文件路径，需与所选检测器匹配。",
        "emotion_model_help": "表情分类模型文件路径。输出仅为视觉线索。",
        "identity_model_help": "用于跨帧匹配匿名学生 ID，不用于确认真实身份。",
        "settings_help": "在这里统一调整数据来源、刷新频率、检测模型和推理设备。",
        "overview_title": "课堂总览",
        "overview_live": "当前画面",
        "overview_history": "历史结果",
        "overview_waiting": "等待数据",
        "overview_students": "学生 ID 数",
        "overview_observed": "已有状态",
        "overview_pending": "待观察",
        "overview_distribution": "状态分布",
        "overview_share": "占比",
        "overview_empty": "暂无可显示的学生状态。",
        "student_detail_title": "学生详情",
        "student_select": "选择学生 ID",
        "student_select_placeholder": "选择一个学生 ID",
        "student_select_empty": "暂无可选择的学生 ID。",
        "student_live_status": "实时状态",
        "student_history_status": "最近记录状态",
        "student_last_seen": "最近更新",
        "student_face_missing": "暂无人脸图片。",
        "student_face_history_missing": "历史结果未保存人脸图片。",
        "camera_index": "摄像头编号",
        "detector_type": "人脸检测器",
        "device": "推理设备",
        "detector_model": "人脸模型",
        "emotion_model": "情绪模型",
        "identity_model": "身份重识别模型",
        "identity_warning": (
            "人脸重识别模型 XML/BIN 未完整提供；学生 ID 仅依赖短时画面关联，"
            "离开画面、遮挡或换位置后可能变化。"
        ),
        "identity_scope": (
            "ID 仅在当前浏览器的本次摄像头会话内有效；"
            "不同设备和新会话不会共享学生 ID。"
        ),
        "json_endpoint": "JSON 接收地址（可选）",
        "json_endpoint_help": "仅主动填写后才发送匿名记录。远程地址必须使用 HTTPS。",
        "delivery_stats": "服务端已接收请求 {sent} 条 · 丢弃 {dropped} 条 · 待发送 {pending} 条",
        "delivery_error": "最近发送失败：{error}。本地 JSONL 仍会继续写入。",
        "start_camera": "开启摄像头",
        "confirm_start": "确认覆盖并启动",
        "cancel_start": "取消启动",
        "stop_camera": "停止摄像头",
        "camera_preview": "实时画面",
        "camera_idle": "点击视频控件中的 START 并允许浏览器访问摄像头。远程访问必须使用 HTTPS。",
        "camera_waiting": "正在加载模型和连接摄像头。首次启动可能需要一些时间。",
        "camera_first_frame": "摄像头已连接，正在等待第一帧画面…",
        "camera_live_detail": "画面已到达，正在实时检测人脸并估计表情。",
        "camera_stopped_detail": "分析已结束。结果保存在 {path}，可在下方查看。",
        "camera_error_detail": "请检查摄像头权限、HTTPS、模型文件路径和推理设备后重试。",
        "confirm_output_warning": "再次点击将清空并覆盖 `{path}`；原始视频不会保存。",
        "camera_starting": "正在启动",
        "camera_running": "实时分析中",
        "camera_stopping": "正在停止",
        "camera_stopped": "已停止",
        "camera_error": "启动失败",
        "camera_stats": "已处理 {frames} 帧 · {fps:.1f} FPS · 实际输入 {resolution}",
        "camera_resolution_unknown": "分辨率待确认",
        "top_emotion": "主要表情（模型）",
        "confidence": "最高表情概率",
        "output_warning": "结果写入所选 JSONL 文件；原始视频不会保存。",
    },
    "en": {
        "sidebar_eyebrow": "LOCAL MONITOR",
        "sidebar_title": "Data source",
        "language": "Language / 语言",
        "path": "JSONL results file",
        "path_help": (
            "Use the path passed to --output in analyze. "
            "Relative paths use the project root."
        ),
        "import_title": "Import data or classroom material",
        "import_upload": "Choose a file",
        "import_help": (
            "JSONL can be used directly; CSV requires field mapping; documents are archived "
            "without entering statistics."
        ),
        "import_mapping": "CSV field mapping",
        "import_track": "Student ID column",
        "import_time": "Video time column (seconds)",
        "import_state": "State column",
        "import_frame": "Frame column",
        "import_no_frame": "Not provided (number rows automatically)",
        "import_use": "Import and use this data",
        "import_ready": "Validated {records} records; skipped {skipped}.",
        "import_archived": "Material archived: {name}",
        "import_invalid": "Import failed: {error}",
        "import_active": "File import is disabled while camera analysis is running.",
        "video_import_title": "Video analysis and playback",
        "video_import_upload": "Choose a classroom video",
        "video_import_help": (
            "The video is analyzed fully in the background; pausing or seeking does not alter "
            "the completed analysis."
        ),
        "video_preview": "Video preview",
        "video_start": "Analyze video",
        "video_running": "Analyzing frame {frame}/{total} at {time:.1f}s",
        "video_failed": "Video analysis failed: {error}",
        "video_cancel": "Cancel analysis",
        "video_cancelled": "Video analysis cancelled.",
        "video_completed": "Video analysis completed: {frames} frames, {observations} records.",
        "video_time": "View video time (seconds)",
        "video_use_results": "Use this video result",
        "refresh": "Auto refresh",
        "refresh_option": "Every {seconds}s",
        "privacy": (
            "The browser accesses its own camera after you start. Frames are sent to the "
            "server for inference; raw video and face images are not saved. Face previews "
            "stay in this session's memory and are cleared when the camera stops."
        ),
        "title": "Classroom state monitor",
        "mapping_title": "Cue interpretation limits",
        "mapping_rows": [
            "The system reports face-expression probabilities and limited facial/head cues; "
            "it does not measure learning state.",
            "Candidate observations are heuristic and need verification against classroom "
            "activity or student work.",
            "The system cannot determine comprehension, focus, cognitive load, or actual "
            "phone use; retain insufficient evidence when cues are inconclusive.",
        ],
        "mapping_temporal": (
            "Temporal rule: expression probabilities are averaged over a 3-second sliding "
            "window with at least 4 valid observations; a candidate must remain stable "
            "for 1.2 seconds before switching."
        ),
        "recent_write": "Recently updated",
        "no_recent_write": "Historical results · no recent updates",
        "updated": "Last update",
        "missing_file": "Results file not found: {path}. Run analyze and check its --output path.",
        "read_error": "Could not read results file: {error}",
        "empty_file": "Results file exists. Waiting for usable face observations.",
        "tracks": "Student IDs in file",
        "observations": "Observations in file",
        "video_time": "Video time",
        "latest_frame": "Latest frame",
        "seconds": "s",
        "skipped": "Skipped {count} invalid or incomplete JSONL records.",
        "state_distribution": "Current teaching observations",
        "track_states": "Latest observation by student ID",
        "track_filter": "Filter student IDs",
        "track_filter_all": "All",
        "track_filter_candidate": "Candidate observations",
        "track_filter_unknown": "Insufficient evidence",
        "no_tracks_for_filter": "No student IDs match this filter.",
        "track_id": "Student ID",
        "state": "Candidate observation",
        "visual_evidence": "Cue summary",
        "secondary_state": "Secondary observation",
        "no_secondary_state": "None",
        "unavailable_load": "Unable to determine",
        "cognitive_load": "Cognitive load",
        "teacher_advice": "Teaching support suggestion",
        "assessment_title": "Teaching support prompt",
        "observation_count": "Observations",
        "eye_closed_cue": "Eye-closure cue",
        "frown_cue": "Frown cue",
        "head_pose_angles": "Head pose angles (Pitch/Yaw/Roll)",
        "facial_cues_title": "Facial action cues",
        "cue_unavailable": "Not measured",
        "cue_triggered": "Candidate triggered",
        "cue_below_threshold": "Below threshold",
        "timestamp": "Time (s)",
        "emotion_trend": "Face-expression model probabilities (not learning state)",
        "recent_observations": "Recent observations",
        "records_title": "Classroom observation records",
        "record_category": "Record category",
        "record_classroom": "Classroom cues",
        "record_attention": "Head-down/distraction cues",
        "record_insufficient": "Insufficient evidence",
        "record_details": "View cues and suggestions",
        "record_time": "{seconds:.1f}s · frame {frame}",
        "record_empty": "No observations in this category.",
        "record_track_note": "Student IDs are valid only for this run and are not verified identities or school IDs.",
        "frame": "Frame",
        "unknown": "Unknown",
        "disclaimer": (
            "Visual cues only, not verified mental state, cognitive load, or learning performance. "
            "Verify against classroom observations."
        ),
        "source": "Source file",
        "state_count": "Student IDs",
        "camera_title": "Live camera",
        "live_records_title": "Live student records",
        "live_student_id": "Student ID",
        "live_state": "Current state",
        "live_sampling": "Collecting observations",
        "live_records_empty": "No student records",
        "live_records_note": "Session-local anonymous IDs. Face previews clear on stop; video is not saved.",
        "results_waiting": "No analysis results yet",
        "live_face_alt": "Face preview for anonymous student ID",
        "menu_title": "Settings",
        "save_settings": "Save settings",
        "settings_saved": "Settings saved and applied.",
        "settings_pending": "Unsaved changes",
        "settings_clean": "Saved, no changes",
        "discard_settings": "Discard changes",
        "task_summary": "Predominant state this session",
        "task_samples": "Observations",
        "task_span": "Observation time range",
        "task_share": "Observation share",
        "task_trend": "Session state timeline",
        "task_time": "Session time (seconds)",
        "task_distribution": "Session state distribution",
        "class_task": "Current session",
        "class_recording": "Recording",
        "class_students": "Students in this session",
        "class_samples": "Class observations",
        "class_trend": "Class state share over time",
        "refresh_help": "Dashboard update interval; does not change the camera frame rate.",
        "detector_type_help": "Face detection algorithm. Switching updates its default model path.",
        "device_help": "Model inference device. GPU requires compatible hardware and drivers.",
        "detector_model_help": "Face detection model path; must match the selected detector.",
        "emotion_model_help": "Facial expression model path. Outputs are visual cues only.",
        "identity_model_help": "Matches anonymous student IDs across frames, not real identities.",
        "settings_help": "Manage the data source, refresh rate, detection models, and inference device here.",
        "overview_title": "Classroom overview",
        "overview_live": "Live view",
        "overview_history": "Historical results",
        "overview_waiting": "Waiting for data",
        "overview_students": "Student IDs",
        "overview_observed": "With a state",
        "overview_pending": "Pending",
        "overview_distribution": "State distribution",
        "overview_share": "Share",
        "overview_empty": "No student states to display.",
        "student_detail_title": "Student details",
        "student_select": "Select student ID",
        "student_select_placeholder": "Select a student ID",
        "student_select_empty": "No student IDs available.",
        "student_live_status": "Live state",
        "student_history_status": "Last recorded state",
        "student_last_seen": "Last updated",
        "student_face_missing": "No face image available.",
        "student_face_history_missing": "Face images are not saved in historical results.",
        "camera_index": "Camera index",
        "detector_type": "Face detector",
        "device": "Inference device",
        "detector_model": "Face model",
        "emotion_model": "Emotion model",
        "identity_model": "Face re-identification model",
        "identity_warning": (
            "The face re-identification XML/BIN files are missing; IDs rely on short-term tracking "
            "and may change after exits, occlusion, or position changes."
        ),
        "identity_scope": (
            "IDs are scoped to this browser's current camera session; devices and new sessions "
            "do not share student IDs."
        ),
        "json_endpoint": "JSON endpoint (optional)",
        "json_endpoint_help": (
            "Anonymous records are sent only when set. Remote URLs require HTTPS."
        ),
        "delivery_stats": "Sent {sent} · dropped {dropped} · queued {pending}",
        "delivery_error": "Latest delivery error: {error}. Local JSONL is still written.",
        "start_camera": "Start camera",
        "confirm_start": "Confirm overwrite and start",
        "cancel_start": "Cancel start",
        "stop_camera": "Stop camera",
        "camera_preview": "Live preview",
        "camera_idle": (
            "Click START in the video control and allow browser camera access. "
            "Remote access requires HTTPS."
        ),
        "camera_waiting": (
            "Loading models and connecting to the camera. "
            "First startup may take a while."
        ),
        "camera_first_frame": "Camera connected. Waiting for the first frame…",
        "camera_live_detail": "Frames received · detecting faces and estimating expressions live.",
        "camera_stopped_detail": "Analysis stopped. Results are in {path} and shown below.",
        "camera_error_detail": (
            "Check browser camera permission, HTTPS, model paths, and inference device, then retry."
        ),
        "confirm_output_warning": (
            "Click again to clear and replace `{path}`. Raw video is not saved."
        ),
        "camera_starting": "Starting",
        "camera_running": "Analyzing live video",
        "camera_stopping": "Stopping",
        "camera_stopped": "Stopped",
        "camera_error": "Startup failed",
        "camera_stats": "{frames} frames processed · {fps:.1f} FPS · input {resolution}",
        "camera_resolution_unknown": "resolution pending",
        "top_emotion": "Top expression (model)",
        "confidence": "Top expression probability",
        "output_warning": "Results are written to the selected JSONL file. Raw video is not saved.",
    },
}

STATE_LABELS = {
    "zh": {
        "engaged": "积极参与/感兴趣",
        "attentive": "认真听讲",
        "confused": "困惑/未听懂（需核实）",
        "bored_drowsy_risk": "走神/困倦/无聊（需核实）",
        "confusion_cue": "困惑（需核实）",
        "head_down_cue": "头部角度偏低（需核实）",
        "phone_use_cue": "疑似低头看手机/屏幕（需核实）",
        "unknown": "证据不足",
    },
    "en": {
        "engaged": "Possible engagement cue (verify)",
        "attentive": "Possible attentive cue (verify)",
        "confused": "Possible confusion cue (verify)",
        "bored_drowsy_risk": "Possible bored/drowsy cue (verify)",
        "confusion_cue": "Possible confusion cue (verify)",
        "head_down_cue": "Low head-angle cue (verify)",
        "phone_use_cue": "Possible phone-use cue (verify)",
        "unknown": "Insufficient evidence",
    },
}

EDUCATIONAL_STATE_LABELS = {
    "zh": {
        "证据不足": "证据不足",
        "积极参与/感兴趣候选（表情线索）": "积极参与/感兴趣",
        "认真听讲候选（中性表情线索）": "认真听讲",
        "低头看屏幕/疑似使用手机候选（需核实）": "疑似低头看手机/屏幕（需核实）",
        "持续低头姿态候选（原因未知，需课堂核实）": "持续低头姿态（需核实）",
        "低头伴随持续闭眼候选（困倦或休息等原因需核实）": "低头伴随持续闭眼（需核实）",
        "持续闭眼候选（困倦或休息等原因需核实）": "持续闭眼（需核实）",
        "走神/困倦/无聊候选线索（表情/姿态需核实）": "走神/困倦/无聊（需核实）",
        "困惑/未听懂候选线索（需课堂核实）": "困惑/未听懂（需核实）",
    },
    "en": {
        "证据不足": "Insufficient evidence",
        "积极参与/感兴趣候选（表情线索）": "Possible engagement cue (verify)",
        "认真听讲候选（中性表情线索）": "Possible attentive cue (verify)",
        "低头看屏幕/疑似使用手机候选（需核实）": "Possible phone-use cue (verify)",
        "持续低头姿态候选（原因未知，需课堂核实）": "Sustained head-down posture (verify cause)",
        "低头伴随持续闭眼候选（困倦或休息等原因需核实）": (
            "Head-down with sustained eye closure (verify)"
        ),
        "持续闭眼候选（困倦或休息等原因需核实）": "Sustained eye closure (verify cause)",
        "走神/困倦/无聊候选线索（表情/姿态需核实）": "Possible bored/drowsy cue (verify)",
        "困惑/未听懂候选线索（需课堂核实）": "Possible confusion cue (verify)",
    },
}

st.set_page_config(
    page_title="Classroom State Monitor",
    page_icon="C",
    layout="wide",
    initial_sidebar_state="collapsed",
)

control_background = "#292827" if st.context.theme.type == "dark" else "#f8f8f7"
st.html(
    f"<style>:root {{ --classroom-control-background: {control_background}; }}</style>"
)

st.markdown(
    """
    <style>
    div:has(> .st-key-app_header) {
        position: sticky;
        top: 3.75rem;
        z-index: 999;
    }
    .st-key-app_header {
        background: #0068b5;
        padding: 10px 18px;
        border-radius: 4px;
    }
    .st-key-live_student_records,
    .st-key-monitor_main_content {
        height: calc(100dvh - 10.5rem) !important;
        min-height: 240px;
        flex-basis: auto;
        flex-shrink: 0;
        overflow-y: auto;
        overflow-x: hidden;
        scrollbar-gutter: stable;
    }
    .st-key-refresh_label p,
    .st-key-detector_label p,
    .st-key-device_label p {
        display: flex;
        align-items: center;
        justify-content: space-between;
        width: 100%;
    }
    .st-key-workspace_view_menu button {
        padding: 0.2rem 0.45rem;
        border: 1px solid #0068b5;
        border-radius: 4px;
        background: #eaf4fb;
        color: #000000;
    }
    .st-key-workspace_view_menu button:hover {
        background: #dceef9;
        border-color: #005a9e;
    }
    .st-key-workspace_view_menu button p {
        font-size: 1.75rem;
        font-weight: 600;
        line-height: 1.2;
        color: #000000;
    }
    .st-key-student_detail_picker_anchor_zh,
    .st-key-student_detail_picker_anchor_en {
        position: relative;
        overflow: visible;
        z-index: 10;
    }
    .st-key-student_detail_picker_anchor_zh div:has(> .st-key-student_detail_picker_menu_zh),
    .st-key-student_detail_picker_anchor_en div:has(> .st-key-student_detail_picker_menu_en) {
        position: absolute !important;
        top: 44px;
        left: 0;
        width: min(400px, calc(100vw - 2rem));
        max-width: calc(100vw - 2rem);
        height: 320px;
        z-index: 1000;
    }
    .st-key-student_detail_picker_button_zh button,
    .st-key-student_detail_picker_button_en button {
        justify-content: space-between;
        color: #000000;
    }
    .st-key-student_detail_picker_button_zh [data-testid="stIconMaterial"],
    .st-key-student_detail_picker_button_en [data-testid="stIconMaterial"] {
        font-size: 16px;
        transform: scale(1.375);
        transform-origin: center;
    }
    .st-key-student_detail_picker_menu_zh,
    .st-key-student_detail_picker_menu_en {
        width: 100% !important;
        max-width: 100%;
        background: var(--secondary-background-color, #ffffff);
        border: 1px solid var(--border-color, #d0d5da);
        border-radius: 6px;
        box-shadow: 0 8px 22px rgba(0, 0, 0, 0.16);
    }
    .st-key-dashboard_language_menu button,
    .st-key-dashboard_refresh_menu button,
    .st-key-live_detector_type_menu button,
    .st-key-live_camera_device_menu button {
        justify-content: space-between;
        text-align: left;
        background: var(--classroom-control-background);
        color: inherit;
        border: 1px solid var(--border-color, #b8bcc2);
        border-radius: 4px;
        min-height: 38px;
    }
    .st-key-browser_jsonl_path input,
    .st-key-live_detector_model input,
    .st-key-live_emotion_model input,
    .st-key-live_identity_model input,
    .st-key-live_json_endpoint input {
        background: var(--classroom-control-background);
        color: inherit;
    }
    .app-brand {
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 14px;
        color: #ffffff;
        min-height: 40px;
    }
    .app-brand-name { font-size: 24px; font-weight: 700; }
    .app-brand-title { font-size: 16px; font-weight: 600; }
    .page-title { font-size: 34px; font-weight: 700; margin: 2px 0 0; }
    .section-title { font-size: 18px; font-weight: 650; margin: 12px 0 4px; }
    .status-live, .status-idle { font-weight: 700; }
    [data-testid="stProgressBar"] { height: 10px; }
    </style>
    """,
    unsafe_allow_html=True,
)

browser_client_id = st.session_state.setdefault(
    "browser_camera_client_id", uuid.uuid4().hex[:12]
)
if "browser_jsonl_path" not in st.session_state:
    st.session_state.browser_jsonl_path = f"outputs/live_predictions_{browser_client_id}.jsonl"
st.session_state.setdefault("live_detector_model", "models/weights/yunet.onnx")
st.session_state.setdefault("live_emotion_model", DEFAULT_EMOTION_MODEL)
st.session_state.setdefault(
    "live_identity_model", "models/weights/face-reidentification-retail-0095.xml"
)
st.session_state.setdefault("live_json_endpoint", "")
st.session_state.setdefault("dashboard_language", "中文")
st.session_state.setdefault("dashboard_refresh_seconds", 1)
st.session_state.setdefault("live_detector_type", "yunet")
st.session_state.setdefault("live_camera_device", "GPU")
settings_keys = (
    "browser_jsonl_path", "dashboard_refresh_seconds", "live_detector_type",
    "live_camera_device", "live_detector_model", "live_emotion_model",
    "live_identity_model", "live_json_endpoint",
)
st.session_state.setdefault(
    "dashboard_saved_settings",
    {key: st.session_state[key] for key in settings_keys},
)
previous_processor = st.session_state.get("browser_camera_processor")
if previous_processor is not None and previous_processor.is_closed:
    st.session_state.browser_camera_processor = None

def _update_detector_path() -> None:
    st.session_state.live_detector_model = (
        "models/weights/scrfd_2.5g.onnx"
        if st.session_state.live_detector_type == "scrfd_2_5g"
        else "models/weights/yunet.onnx"
    )


def _save_dashboard_settings() -> None:
    st.session_state.dashboard_saved_settings = {
        key: st.session_state[key] for key in settings_keys
    }


def _discard_dashboard_settings() -> None:
    for key, value in st.session_state.dashboard_saved_settings.items():
        st.session_state[key] = value


def _update_workspace_view() -> None:
    st.session_state.dashboard_workspace_view = st.session_state.workspace_view_menu


def _preferred_csv_column(headers: tuple[str, ...], candidates: tuple[str, ...]) -> int:
    lowered = [header.lower() for header in headers]
    for candidate in candidates:
        if candidate in lowered:
            return lowered.index(candidate)
    return 0


def _render_video_task_status(text: dict[str, Any], locale: str) -> None:
    manager = st.session_state.get("dashboard_video_task_manager")
    task = manager.latest() if manager is not None else None
    if task is None:
        return

    snapshot = task.snapshot()
    status = snapshot["status"]
    if status in {"queued", "running"}:
        st.progress(float(snapshot["progress"]))
        st.caption(
            text["video_running"].format(
                frame=int(snapshot["frames_processed"]),
                total=int(snapshot["total_frames"]),
                time=float(snapshot["timestamp_seconds"]),
            )
        )
        st.button(text["video_cancel"], key="dashboard_video_cancel", on_click=task.cancel)
        return
    if status == "cancelled":
        st.warning(text["video_cancelled"])
        return
    if status == "failed":
        st.error(text["video_failed"].format(error=snapshot.get("error") or "unknown"))
        return

    summary = snapshot.get("summary") or {}
    st.success(
        text["video_completed"].format(
            frames=int(summary.get("frames_processed", snapshot["frames_processed"])),
            observations=int(summary.get("observations", 0)),
        )
    )
    result_path = Path(str(snapshot["result_path"]))
    if not result_path.is_file():
        return
    records, skipped = _read_records(result_path)
    duration = max(
        float(summary.get("duration_seconds", 0.0)),
        max((float(record["timestamp_seconds"]) for record in records), default=0.0),
    )
    max_time = max(duration, 0.1)
    try:
        playback_time = float(
            st.session_state.get("dashboard_video_playback_time", 0.0)
        )
    except (TypeError, ValueError):
        playback_time = 0.0
    st.session_state.dashboard_video_playback_time = clamp_playback_time(
        playback_time, max_time
    )
    selected_time = st.slider(
        text["video_time"],
        min_value=0.0,
        max_value=max_time,
        step=0.1,
        key="dashboard_video_playback_time",
    )
    current_records = records_at_time(records, selected_time)
    if current_records:
        st.dataframe(
            [
                {
                    text["track_id"]: record["track_id"],
                    text["state"]: _student_state_display(record, locale),
                    text["timestamp"]: round(float(record["timestamp_seconds"]), 3),
                    text["frame"]: int(record["frame_index"]),
                }
                for record in current_records
            ],
            hide_index=True,
            width="stretch",
        )
    st.caption(text["import_ready"].format(records=len(records), skipped=skipped))
    if st.button(text["video_use_results"], key="dashboard_video_use_results"):
        selected_path = str(result_path)
        st.session_state.browser_jsonl_path = selected_path
        st.session_state.dashboard_saved_settings["browser_jsonl_path"] = selected_path
        st.rerun()


def _render_dashboard_video(
    text: dict[str, Any],
    *,
    locale: str,
    detector_type: str,
    device: str,
    detector_model: str,
    emotion_model: str,
    identity_model: str,
) -> None:
    st.caption(text["video_import_help"])
    manager = st.session_state.setdefault("dashboard_video_task_manager", VideoTaskManager())
    current_task = manager.latest()
    task_active = current_task is not None and current_task.status in {"queued", "running"}
    camera_active = st.session_state.get("browser_camera_active", False)
    uploaded = st.file_uploader(
        text["video_import_upload"],
        type=["mp4", "mov", "mkv", "webm"],
        key="dashboard_video_upload",
        disabled=task_active or camera_active,
    )
    if uploaded is not None and not task_active:
        content = uploaded.getvalue()
        signature = (uploaded.name, len(content), hashlib.sha256(content).hexdigest())
        pending = st.session_state.get("dashboard_pending_video")
        if pending is None or pending.get("signature") != signature:
            try:
                stored = SessionUploadStore(
                    "outputs/imports", st.session_state.browser_camera_client_id
                ).save(io.BytesIO(content), uploaded.name)
            except ImportValidationError as error:
                st.error(text["import_invalid"].format(error=error))
                return
            pending = {
                "signature": signature,
                "source_id": stored.source_id,
                "name": stored.original_name,
                "path": str(stored.path),
            }
            st.session_state.dashboard_pending_video = pending

        st.markdown(f'**{text["video_preview"]}**')
        st.video(content)
        playback_time = _video_time_sync(
            seek_seconds=st.session_state.get("dashboard_video_playback_time", 0.0),
            key="dashboard_video_time_sync",
            default=0.0,
        )
        if isinstance(playback_time, (int, float)):
            st.session_state.dashboard_video_playback_time = float(playback_time)
        if st.button(
            text["video_start"],
            key="dashboard_video_start",
            type="primary",
            disabled=camera_active,
        ):
            video_path = Path(str(pending["path"]))
            result_path = video_path.parent / f'{pending["source_id"]}-results.jsonl'
            task = VideoAnalysisTask(
                source_id=str(pending["source_id"]),
                source_name=str(pending["name"]),
                video_path=video_path,
                result_path=result_path,
            )
            manager.start(
                task,
                lambda active_task: analyze_uploaded_video(
                    active_task,
                    detector_type=detector_type,
                    detector_model=detector_model,
                    emotion_model=emotion_model,
                    identity_model=identity_model,
                    device=device,
                ),
            )
            st.rerun()

    _render_video_task_status(text, locale)


def _render_dashboard_import(text: dict[str, Any]) -> None:
    st.subheader(text["import_title"])
    st.caption(text["import_help"])
    uploaded = st.file_uploader(
        text["import_upload"],
        type=["jsonl", "csv", "txt", "md", "pdf", "doc", "docx"],
        key="dashboard_import_file",
        disabled=st.session_state.get("browser_camera_active", False),
    )
    if uploaded is None:
        if st.session_state.get("browser_camera_active", False):
            st.caption(text["import_active"])
        return

    content = uploaded.getvalue()
    digest = hashlib.sha256(content).hexdigest()
    signature = (uploaded.name, len(content), digest)
    pending = st.session_state.get("dashboard_pending_import")
    if pending is None or pending.get("signature") != signature:
        try:
            stored = SessionUploadStore(
                "outputs/imports", st.session_state.browser_camera_client_id
            ).save(io.BytesIO(content), uploaded.name)
        except ImportValidationError as error:
            st.error(text["import_invalid"].format(error=error))
            return
        pending = {
            "signature": signature,
            "source_id": stored.source_id,
            "name": stored.original_name,
            "path": str(stored.path),
            "category": stored.category,
        }
        st.session_state.dashboard_pending_import = pending

    stored_path = Path(str(pending["path"]))
    if pending["category"] == "documents":
        st.success(text["import_archived"].format(name=pending["name"]))
        return

    csv_mapping = None
    if stored_path.suffix.lower() == ".csv":
        try:
            headers = preview_csv_headers(stored_path)
        except (OSError, ImportValidationError) as error:
            st.error(text["import_invalid"].format(error=error))
            return
        digest_prefix = str(digest)[:8]
        st.markdown(f'**{text["import_mapping"]}**')
        track_column = st.selectbox(
            text["import_track"],
            headers,
            index=_preferred_csv_column(
                headers, ("track_id", "student_id", "student", "id")
            ),
            key=f"dashboard_import_track_{digest_prefix}",
        )
        time_column = st.selectbox(
            text["import_time"],
            headers,
            index=_preferred_csv_column(
                headers, ("timestamp_seconds", "time_seconds", "seconds", "time")
            ),
            key=f"dashboard_import_time_{digest_prefix}",
        )
        state_column = st.selectbox(
            text["import_state"],
            headers,
            index=_preferred_csv_column(
                headers, ("state", "status", "label")
            ),
            key=f"dashboard_import_state_{digest_prefix}",
        )
        frame_options = (text["import_no_frame"], *headers)
        frame_choice = st.selectbox(
            text["import_frame"],
            frame_options,
            index=0,
            key=f"dashboard_import_frame_{digest_prefix}",
        )
        csv_mapping = CsvFieldMapping(
            track_id=track_column,
            timestamp_seconds=time_column,
            state=state_column,
            frame_index=None if frame_choice == text["import_no_frame"] else frame_choice,
        )

    try:
        imported = parse_records(stored_path, csv_mapping=csv_mapping)
    except (OSError, ImportValidationError) as error:
        st.error(text["import_invalid"].format(error=error))
        return
    st.info(
        text["import_ready"].format(
            records=len(imported.records), skipped=imported.skipped_lines
        )
    )
    if not imported.records:
        return
    if st.button(text["import_use"], key="dashboard_import_use", type="primary"):
        validated_path = stored_path.parent / f'{pending["source_id"]}-validated.jsonl'
        write_records_jsonl(validated_path, imported.records)
        selected_path = str(validated_path)
        st.session_state.browser_jsonl_path = selected_path
        st.session_state.dashboard_saved_settings["browser_jsonl_path"] = selected_path
        st.rerun()


with st.container(key="app_header"):
    menu_column, brand_column, language_column = st.columns(
        [0.45, 4, 1], gap="small", vertical_alignment="center"
    )
    language_choice = language_column.menu_button(
        st.session_state.dashboard_language,
        options=["中文", "English"],
        key="dashboard_language_menu",
        type="secondary",
        width="stretch",
        disabled=st.session_state.get("browser_camera_active", False),
    )
    if language_choice is not None:
        st.session_state.dashboard_language = language_choice
        st.rerun()
    language_choice = st.session_state.dashboard_language
    language_code = "zh" if language_choice == "中文" else "en"
    text = TEXT[language_code]
    header_title = "智能教室示例应用" if language_code == "zh" else "Smart classroom demo"
    brand_column.markdown(
        '<div class="app-brand"><span class="app-brand-name">intel</span>'
        f'<span class="app-brand-title">{header_title}</span></div>',
        unsafe_allow_html=True,
    )
    with menu_column:
        with st.popover(":material/menu:", help=text["menu_title"]):
            st.subheader(text["menu_title"])
            st.caption(text["settings_help"])
            with st.expander(text["import_title"]):
                _render_dashboard_import(text)
            jsonl_path = st.text_input(
                text["path"],
                key="browser_jsonl_path",
                help=text["path_help"],
                disabled=st.session_state.get("browser_camera_active", False),
            )
            with st.container(key="refresh_label"):
                st.markdown(text["refresh"], help=text["refresh_help"])
            refresh_choice = st.menu_button(
                text["refresh_option"].format(seconds=st.session_state.dashboard_refresh_seconds),
                options=[1, 2, 5],
                format_func=lambda value: text["refresh_option"].format(seconds=value),
                key="dashboard_refresh_menu",
                width="stretch",
            )
            if refresh_choice is not None:
                st.session_state.dashboard_refresh_seconds = refresh_choice
                st.rerun()
            refresh_seconds = st.session_state.dashboard_refresh_seconds
            with st.container(key="detector_label"):
                st.markdown(text["detector_type"], help=text["detector_type_help"])
            detector_choice = st.menu_button(
                "YuNet" if st.session_state.live_detector_type == "yunet" else "SCRFD-2.5G",
                options=["yunet", "scrfd_2_5g"],
                format_func=lambda value: "YuNet" if value == "yunet" else "SCRFD-2.5G",
                key="live_detector_type_menu",
                disabled=st.session_state.get("browser_camera_active", False),
                width="stretch",
            )
            if detector_choice is not None:
                st.session_state.live_detector_type = detector_choice
                _update_detector_path()
                st.rerun()
            detector_type = st.session_state.live_detector_type
            with st.container(key="device_label"):
                st.markdown(text["device"], help=text["device_help"])
            device_choice = st.menu_button(
                st.session_state.live_camera_device,
                options=["GPU", "CPU"],
                key="live_camera_device_menu",
                width="stretch",
                disabled=st.session_state.get("browser_camera_active", False),
            )
            if device_choice is not None:
                st.session_state.live_camera_device = device_choice
                st.rerun()
            device = st.session_state.live_camera_device
            model_columns = st.columns(2)
            detector_model = model_columns[0].text_input(
                text["detector_model"],
                help=text["detector_model_help"],
                disabled=st.session_state.get("browser_camera_active", False),
                key="live_detector_model",
            )
            emotion_model = model_columns[1].text_input(
                text["emotion_model"],
                help=text["emotion_model_help"],
                disabled=st.session_state.get("browser_camera_active", False),
                key="live_emotion_model",
            )
            identity_model = st.text_input(
                text["identity_model"],
                help=text["identity_model_help"],
                disabled=st.session_state.get("browser_camera_active", False),
                key="live_identity_model",
            )
            json_endpoint = st.text_input(
                text["json_endpoint"],
                help=text["json_endpoint_help"],
                disabled=st.session_state.get("browser_camera_active", False),
                key="live_json_endpoint",
            )
            settings_dirty = any(
                st.session_state[key] != st.session_state.dashboard_saved_settings[key]
                for key in settings_keys
            )
            if settings_dirty:
                st.badge(text["settings_pending"], icon=":material/edit:", color="orange")
            else:
                st.badge(text["settings_clean"], icon=":material/check:", color="green")
            save_column, discard_column = st.columns(2)
            save_column.button(
                text["save_settings"],
                icon=":material/save:",
                key="dashboard_save_settings",
                type="primary",
                width="stretch",
                disabled=not settings_dirty or st.session_state.get("browser_camera_active", False),
                on_click=_save_dashboard_settings,
            )
            discard_column.button(
                text["discard_settings"],
                icon=":material/undo:",
                key="dashboard_discard_settings",
                width="stretch",
                disabled=not settings_dirty,
                on_click=_discard_dashboard_settings,
            )
            st.caption(text["privacy"])

saved_settings = st.session_state.dashboard_saved_settings
jsonl_path = saved_settings["browser_jsonl_path"]
refresh_seconds = saved_settings["dashboard_refresh_seconds"]
detector_type = saved_settings["live_detector_type"]
device = saved_settings["live_camera_device"]
detector_model = saved_settings["live_detector_model"]
emotion_model = saved_settings["live_emotion_model"]
identity_model = saved_settings["live_identity_model"]
json_endpoint = saved_settings["live_json_endpoint"]

@st.fragment(run_every=f"{refresh_seconds}s")
def render_monitor(
    path_text: str,
    locale: str,
    detector_type: str,
    device: str,
    detector_model: str,
    emotion_model: str,
    identity_model: str,
    json_endpoint: str,
) -> None:
    text = TEXT[locale]
    main_column, records_column = st.columns([3, 1], gap="medium")
    with records_column:
        live_records_panel = st.container(
            border=True, key="live_student_records"
        )
    with main_column, st.container(key="monitor_main_content"):
        st.markdown(f'<div class="page-title">{text["title"]}</div>', unsafe_allow_html=True)
        _render_monitor_content(
            path_text, locale, detector_type, device, detector_model,
            emotion_model, identity_model, json_endpoint, live_records_panel,
        )


def _render_monitor_content(
    path_text: str,
    locale: str,
    detector_type: str,
    device: str,
    detector_model: str,
    emotion_model: str,
    identity_model: str,
    json_endpoint: str,
    live_records_panel,
) -> None:
    text = TEXT[locale]
    browser_client_id = st.session_state.browser_camera_client_id
    camera_active = st.session_state.get("browser_camera_active", False)

    with st.expander(text["video_import_title"], expanded=False):
        _render_dashboard_video(
            text,
            locale=locale,
            detector_type=detector_type,
            device=device,
            detector_model=detector_model,
            emotion_model=emotion_model,
            identity_model=identity_model,
        )

    with st.expander(text["camera_title"], expanded=True):
        try:
            from streamlit_webrtc import webrtc_streamer
        except ImportError:
            st.error("Install browser camera support with `pip install -e '.[dashboard]'`.")
            return

        from classroom_emotion.live_camera import BrowserCameraProcessor

        endpoint = json_endpoint.strip() or None
        processor_signature = (
            browser_client_id,
            detector_model,
            emotion_model,
            identity_model,
            device,
            path_text,
            locale,
            detector_type,
            endpoint,
        )
        processor = st.session_state.get("browser_camera_processor")
        if (
            processor is None
            or processor.is_closed
            or processor.signature != processor_signature
        ):
            if processor is not None:
                processor.close()
            processor = BrowserCameraProcessor(
                client_id=browser_client_id,
                detector_model=detector_model,
                emotion_model=emotion_model,
                identity_model=identity_model,
                device=device,
                output_path=path_text,
                language=locale,
                detector_type=detector_type,
                json_endpoint=endpoint,
            )
            st.session_state.browser_camera_processor = processor

        with st.container():
            rtc_context = webrtc_streamer(
                key=f"browser-camera-{browser_client_id}",
                video_frame_callback=processor.receive,
                on_video_ended=processor.close,
                media_stream_constraints={
                    "video": {
                        "width": {"ideal": CAMERA_INPUT.width},
                        "height": {"ideal": CAMERA_INPUT.height},
                        "frameRate": {"ideal": CAMERA_INPUT.fps, "max": CAMERA_INPUT.fps},
                    },
                    "audio": False,
                },
                rtc_configuration={
                    "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
                },
            )
        camera_active = bool(rtc_context.state.playing)
        st.session_state.browser_camera_active = camera_active
        camera_status = processor.snapshot()
        if live_records_panel is not None:
            with live_records_panel:
                _render_live_camera_records(
                    camera_status["recent_records"],
                    locale,
                    active_track_ids=set(camera_status["active_track_ids"]),
                )
        if not camera_status["identity_reidentification"]:
            st.warning(text["identity_warning"])
        if camera_status["frame_count"]:
            st.session_state.browser_camera_result_source = path_text
            st.session_state.browser_camera_result_path = camera_status["output_path"]
            path_text = camera_status["output_path"]
        elif st.session_state.get("browser_camera_result_source") == path_text:
            path_text = st.session_state.browser_camera_result_path
        if camera_status["error"]:
            st.error(camera_status["error"])
        elif camera_active:
            capture_width = camera_status["capture_width"]
            capture_height = camera_status["capture_height"]
            resolution = (
                f"{capture_width}x{capture_height}"
                if capture_width and capture_height
                else text["camera_resolution_unknown"]
            )
            st.success(
                text["camera_stats"].format(
                    frames=camera_status["frame_count"],
                    fps=camera_status["fps"],
                    resolution=resolution,
                )
            )
        if camera_status.get("delivery") is not None:
            st.caption(text["delivery_stats"].format(**camera_status["delivery"]))
            if camera_status["delivery"]["last_error"]:
                st.warning(
                    text["delivery_error"].format(
                        error=camera_status["delivery"]["last_error"]
                    )
                )
        processor.configure_calibration(None, "off")

    path = Path(path_text).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path

    file_stat = None
    records: list[dict[str, Any]] = []
    skipped_lines = 0
    try:
        file_stat = path.stat()
    except FileNotFoundError:
        pass
    except OSError as error:
        st.error(text["read_error"].format(error=error))
        return

    if file_stat is not None:
        try:
            records, skipped_lines = _read_records(path)
        except OSError as error:
            st.error(text["read_error"].format(error=error))
            return
        last_write = datetime.fromtimestamp(file_stat.st_mtime).astimezone()
        seconds_since_write = (datetime.now().astimezone() - last_write).total_seconds()
        recently_updated = seconds_since_write <= max(5, refresh_seconds * 3)
        status_class = "status-live" if recently_updated else "status-idle"
        status_text = text["recent_write"] if recently_updated else text["no_recent_write"]
        status_column, file_column = st.columns([1, 2])
        with status_column:
            st.markdown(
                f'<span class="{status_class}">● {status_text}</span>',
                unsafe_allow_html=True,
            )
        with file_column:
            st.caption(
                f'{text["source"]}: {escape(path.name)} · '
                f'{text["updated"]} {last_write:%H:%M:%S}'
            )
    elif not camera_active:
        st.caption(text["results_waiting"])

    student_records = _dashboard_student_records(
        records,
        camera_active=camera_active,
        active_track_ids=set(camera_status["active_track_ids"]),
        live_records=camera_status["recent_records"],
    )
    if skipped_lines:
        st.warning(text["skipped"].format(count=skipped_lines))
    _render_student_workspace(
        student_records, locale, camera_active=camera_active, session_records=records,
        session_faces={
            int(record["track_id"]): record["face_jpeg"]
            for record in camera_status["recent_records"]
            if camera_active and record.get("face_jpeg")
        },
    )
    st.caption(text["disclaimer"])


def _render_student_workspace(
    students: list[dict[str, Any]], locale: str, *, camera_active: bool,
    session_records: list[dict[str, Any]],
    session_faces: dict[int, bytes],
) -> None:
    text = TEXT[locale]
    view_names = {"overview": text["overview_title"], "student": text["student_detail_title"]}
    st.session_state.setdefault("dashboard_workspace_view", "overview")
    st.menu_button(
        view_names[st.session_state.dashboard_workspace_view],
        options=["overview", "student"],
        format_func=lambda value, current=st.session_state.dashboard_workspace_view: (
            f'{view_names[value]} :material/check:'
            if value == current
            else view_names[value]
        ),
        key="workspace_view_menu",
        type="tertiary",
        on_click=_update_workspace_view,
    )
    if st.session_state.dashboard_workspace_view == "student":
        _render_student_detail(
            students, locale, camera_active=camera_active,
            session_records=session_records, session_faces=session_faces,
        )
        return
    task_observations = {
        (int(record["track_id"]), float(record.get("timestamp_seconds", 0.0))): record
        for record in session_records
    }
    for student in students:
        task_observations.setdefault(
            (int(student["track_id"]), float(student.get("timestamp_seconds", 0.0))), student
        )
    task_students = {track_id for track_id, _ in task_observations}
    overview_mode = (
        f'{text["class_task"]} · {text["class_recording"]}'
        if camera_active
        else text["overview_history"] if task_observations else text["overview_waiting"]
    )
    st.caption(overview_mode)

    metrics = st.columns(3, gap="small")
    metrics[0].metric(text["class_students"], len(task_students))
    metrics[1].metric(text["class_samples"], len(task_observations))
    times = [timestamp for _, timestamp in task_observations]
    metrics[2].metric(
        text["task_span"], f"{min(times):.1f}s - {max(times):.1f}s" if times else "--"
    )

    st.markdown(f'**{text["task_distribution"]}**')
    if task_observations:
        import altair as alt

        counts: dict[str, int] = {}
        buckets: dict[int, dict[str, int]] = {}
        bucket_seconds = max(1, int((max(times) - min(times)) / 120) + 1)
        for (_, timestamp), record in task_observations.items():
            state_key = (
                "unknown" if "cold_start" in record.get("evidence", [])
                else str(record.get("state", "unknown"))
            )
            label = STATE_LABELS[locale].get(state_key, text["unknown"])
            counts[label] = counts.get(label, 0) + 1
            bucket = int(timestamp // bucket_seconds) * bucket_seconds
            bucket_counts = buckets.setdefault(bucket, {})
            bucket_counts[label] = bucket_counts.get(label, 0) + 1
        distribution = [
            {
                text["state"]: label,
                text["task_samples"]: count,
                text["task_share"]: f"{count / len(task_observations):.0%}",
            }
            for label, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        ]
        st.dataframe(
            distribution,
            hide_index=True,
            width="stretch",
            alt=text["task_distribution"],
        )
        timeline = [
            {"seconds": bucket, "state": label, "share": bucket_counts.get(label, 0) / sum(bucket_counts.values())}
            for bucket, bucket_counts in sorted(buckets.items())
            for label in sorted(counts)
        ]
        st.markdown(f'**{text["class_trend"]}**')
        chart = alt.Chart(alt.Data(values=timeline)).mark_line(point=True).encode(
            x=alt.X("seconds:Q", title=text["task_time"], scale=alt.Scale(zero=False)),
            y=alt.Y("share:Q", title=text["task_share"], axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("state:N", title=text["state"]),
            tooltip=[
                alt.Tooltip("seconds:Q", title=text["task_time"]),
                alt.Tooltip("state:N", title=text["state"]),
                alt.Tooltip("share:Q", title=text["task_share"], format=".0%"),
            ],
        ).properties(height=240)
        st.altair_chart(chart, width="stretch", alt=text["class_trend"])
    else:
        st.info(text["overview_empty"])


def _set_student_selection(selection_key: str, track_id: int) -> None:
    st.session_state[selection_key] = track_id


def _toggle_student_picker(open_key: str) -> None:
    st.session_state[open_key] = not st.session_state.get(open_key, False)


def _render_student_detail(
    students: list[dict[str, Any]], locale: str, *, camera_active: bool,
    session_records: list[dict[str, Any]], session_faces: dict[int, bytes],
) -> None:
    text = TEXT[locale]
    student_by_id = {
        int(record["track_id"]): record
        for record in _latest_dashboard_records(session_records)
    }
    student_by_id.update({int(record["track_id"]): record for record in students})
    if not student_by_id:
        st.info(text["student_select_empty"])
        return

    selection_key = f"student_detail_id_{locale}"
    selected_id = st.session_state.get(selection_key)
    if selected_id not in student_by_id:
        selected_id = 1 if 1 in student_by_id else min(student_by_id)
        st.session_state[selection_key] = selected_id

    picker_open_key = f"student_detail_picker_open_{locale}"
    st.session_state.setdefault(picker_open_key, False)
    with st.container(key=f"student_detail_picker_anchor_{locale}"):
        st.button(
            f'{text["student_select"]}: {selected_id}',
            key=f"student_detail_picker_button_{locale}",
            icon=(":material/arrow_drop_up:" if st.session_state[picker_open_key]
                  else ":material/arrow_drop_down:"),
            on_click=_toggle_student_picker,
            args=(picker_open_key,),
            width=240,
        )
        if st.session_state[picker_open_key]:
            with st.container(
                height=320,
                border=False,
                key=f"student_detail_picker_menu_{locale}",
            ):
                for track_id in sorted(student_by_id):
                    id_column, face_column = st.columns([1, 0.18], vertical_alignment="center")
                    with id_column:
                        label = str(track_id)
                        if track_id == selected_id:
                            label += " :material/check:"
                        st.button(
                            label,
                            key=f"student_detail_option_{locale}_{track_id}",
                            on_click=_set_student_selection,
                            args=(selection_key, track_id),
                            width="stretch",
                        )
                    with face_column:
                        face_jpeg = session_faces.get(track_id) if camera_active else None
                        if face_jpeg:
                            st.image(
                                face_jpeg,
                                width=40,
                                alt=f'{text["live_face_alt"]} {track_id}',
                            )
                        else:
                            st.markdown(":material/account_circle:")

    if selected_id is None:
        return

    student = student_by_id[int(selected_id)]
    observations_by_time = {
        float(record.get("timestamp_seconds", 0.0)): record
        for record in session_records
        if int(record["track_id"]) == int(selected_id)
    }
    latest_time = float(student.get("timestamp_seconds", 0.0))
    observations_by_time.setdefault(latest_time, student)
    observations = [observations_by_time[timestamp] for timestamp in sorted(observations_by_time)]
    state_counts: dict[str, int] = {}
    for record in observations:
        state = (
            "unknown" if "cold_start" in record.get("evidence", [])
            else str(record.get("state", "unknown"))
        )
        state_counts[state] = state_counts.get(state, 0) + 1
    ranked_states = sorted(state_counts, key=lambda state: (-state_counts[state], state))
    predominant_state = ranked_states[0]
    face_column, details_column = st.columns([1, 3], gap="medium")
    with face_column:
        face_jpeg = session_faces.get(int(selected_id)) if camera_active else None
        if face_jpeg:
            st.image(
                face_jpeg,
                width="stretch",
                alt=f'{text["live_face_alt"]} {selected_id}',
            )
        else:
            st.info(
                text["student_face_missing"]
                if camera_active
                else text["student_face_history_missing"]
            )
    with details_column:
        st.markdown(f'**{text["live_student_id"]}: {selected_id}**')
        st.markdown(
            f'**{text["task_summary"]}:** '
            f'{STATE_LABELS[locale].get(predominant_state, text["unknown"])} '
            f'({state_counts[predominant_state] / len(observations):.0%})'
        )
        summary_columns = st.columns(2)
        summary_columns[0].metric(text["task_samples"], len(observations))
        summary_columns[1].metric(
            text["task_span"],
            f'{min(observations_by_time):.1f}s - {max(observations_by_time):.1f}s',
        )

    st.markdown(f'**{text["task_distribution"]}**')
    st.dataframe(
        [
            {
                text["state"]: STATE_LABELS[locale].get(state, text["unknown"]),
                text["task_samples"]: state_counts[state],
                text["task_share"]: f"{state_counts[state] / len(observations):.0%}",
            }
            for state in ranked_states
        ],
        hide_index=True,
        width="stretch",
        alt=text["task_distribution"],
    )
    import altair as alt

    timeline = [
        {
            "seconds": timestamp,
            "state": STATE_LABELS[locale].get(
                "unknown" if "cold_start" in record.get("evidence", [])
                else str(record.get("state", "unknown")), text["unknown"]
            ),
        }
        for timestamp, record in sorted(observations_by_time.items())
    ]
    st.markdown(f'**{text["task_trend"]}**')
    chart = alt.Chart(alt.Data(values=timeline)).mark_line(
        interpolate="step-after", point=True
    ).encode(
        x=alt.X("seconds:Q", title=text["task_time"], scale=alt.Scale(zero=False)),
        y=alt.Y("state:N", title=text["state"]),
        order=alt.Order("seconds:Q"),
        tooltip=[
            alt.Tooltip("seconds:Q", title=text["task_time"], format=".1f"),
            alt.Tooltip("state:N", title=text["state"]),
        ],
    ).properties(height=240)
    st.altair_chart(chart, width="stretch", alt=text["task_trend"])


def _student_state_display(record: dict[str, Any], locale: str) -> str:
    if "cold_start" in record.get("evidence", []):
        return TEXT[locale]["live_sampling"]
    state = _educational_state_display(record, locale)
    if (
        "state_held" in record.get("evidence", [])
        or record.get("state_duration_seconds", 0.0) >= LIVE_STATE_VERIFY_DISPLAY_SECONDS
    ):
        state = (
            state.replace("（需核实）", "")
            .replace("，需核实", "")
            .replace(" (verify cause)", "")
            .replace(" (verify)", "")
        )
    return state


def _render_live_camera_records(
    records: list[dict[str, Any]], locale: str, *, active_track_ids: set[int]
) -> None:
    text = TEXT[locale]
    st.markdown(f'**{text["live_records_title"]}**')
    latest_by_track: dict[int, dict[str, Any]] = {}
    for record in records:
        track_id = int(record["track_id"])
        if track_id not in active_track_ids:
            continue
        previous = latest_by_track.get(track_id)
        if previous is None or float(record.get("timestamp_seconds", 0.0)) > float(
            previous.get("timestamp_seconds", 0.0)
        ):
            latest_by_track[track_id] = record

    if not latest_by_track:
        st.info(text["live_records_empty"])
        return

    for record in latest_by_track.values():
        track_id = int(record["track_id"])
        with st.container(border=True):
            face_column, details_column = st.columns([0.85, 1.5], gap="small")
            face_column.image(
                record["face_jpeg"],
                width="stretch",
                alt=f'{text["live_face_alt"]} {track_id}',
            )
            details_column.caption(record["recorded_at"])
            details_column.markdown(f'**{text["live_student_id"]}: {track_id}**')
            details_column.markdown(
                f'**{text["live_state"]}:** {_student_state_display(record, locale)}'
            )


def _facial_cue_display(
    record: dict[str, Any], cue_name: str, evidence_name: str, locale: str
) -> str:
    cues = record.get("facial_cues", {})
    score = cues.get(cue_name) if isinstance(cues, dict) else None
    if score is None:
        return TEXT[locale]["cue_unavailable"]
    status = (
        TEXT[locale]["cue_triggered"]
        if evidence_name in record.get("evidence", [])
        else TEXT[locale]["cue_below_threshold"]
    )
    return f"{float(score):.2f} · {status}"


def _head_pose_display(record: dict[str, Any], locale: str) -> str:
    cues = record.get("facial_cues", {})
    if not isinstance(cues, dict):
        return TEXT[locale]["cue_unavailable"]
    values = tuple(
        cues.get(name)
        for name in (
            "head_pitch_degrees",
            "head_yaw_degrees",
            "head_roll_degrees",
        )
    )
    if any(value is None for value in values):
        return TEXT[locale]["cue_unavailable"]
    pitch, yaw, roll = (float(value) for value in values)
    return f"{pitch:+.1f}° · {yaw:+.1f}° · {roll:+.1f}°"


def _educational_state_display(record: dict[str, Any], locale: str) -> str:
    primary_state = record.get("primary_state")
    if isinstance(primary_state, str) and primary_state:
        display = EDUCATIONAL_STATE_LABELS[locale].get(primary_state, primary_state)
    else:
        state = str(record.get("state", "unknown"))
        display = STATE_LABELS[locale].get(state, TEXT[locale]["unknown"])
    if locale == "zh":
        display = (
            display.replace("候选", "")
            .replace("（中性表情线索）", "")
            .replace("（表情线索）", "")
        )
    if "state_held" in record.get("evidence", []):
        return f"{display}（保持中）" if locale == "zh" else f"{display} (held)"
    return display


def _record_order(record: dict[str, Any]) -> tuple[float, int]:
    return float(record.get("timestamp_seconds", 0.0)), int(record.get("frame_index", 0))


def _latest_dashboard_records(
    records: list[dict[str, Any]], *, active_track_ids: set[int] | None = None
) -> list[dict[str, Any]]:
    latest_by_track: dict[int, dict[str, Any]] = {}
    for record in records:
        track_id = int(record["track_id"])
        if active_track_ids is not None and track_id not in active_track_ids:
            continue
        previous = latest_by_track.get(track_id)
        if previous is None or _record_order(record) >= _record_order(previous):
            latest_by_track[track_id] = record
    return sorted(latest_by_track.values(), key=lambda record: int(record["track_id"]))


def _dashboard_student_records(
    records: list[dict[str, Any]],
    *,
    camera_active: bool,
    active_track_ids: set[int],
    live_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if not camera_active:
        return _latest_dashboard_records(records)

    latest = {
        int(record["track_id"]): record
        for record in _latest_dashboard_records(records, active_track_ids=active_track_ids)
    }
    live = {int(record["track_id"]): record for record in live_records}
    students = []
    for track_id in sorted(active_track_ids):
        record = dict(
            latest.get(
                track_id,
                {
                    "track_id": track_id,
                    "state": "unknown",
                    "evidence": ["cold_start"],
                    "timestamp_seconds": 0.0,
                    "frame_index": 0,
                },
            )
        )
        if track_id in live:
            live_record = live[track_id]
            if float(live_record.get("timestamp_seconds", 0.0)) >= float(
                record.get("timestamp_seconds", 0.0)
            ):
                record.update(live_record)
            else:
                for field in ("face_jpeg", "face_quality"):
                    if field in live_record:
                        record[field] = live_record[field]
        students.append(record)
    return students


def _read_records(path: Path) -> tuple[list[dict[str, Any]], int]:
    result = parse_records(path)
    return [dict(record) for record in result.records], result.skipped_lines


render_monitor(
    jsonl_path,
    language_code,
    detector_type,
    device,
    detector_model,
    emotion_model,
    identity_model,
    json_endpoint,
)
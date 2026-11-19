import json
import tempfile
import unittest
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


@unittest.skipUnless(
    find_spec("streamlit") and find_spec("streamlit_webrtc") and find_spec("PIL"),
    "Dashboard dependencies are required",
)
class DashboardWorkspaceTests(unittest.TestCase):
    def test_live_selection_updates_state_and_shows_face(self) -> None:
        from PIL import Image
        from streamlit.testing.v1 import AppTest

        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "results.jsonl"
            records = [
                {"track_id": 1, "frame_index": 30, "timestamp_seconds": 1.0, "state": "attentive"},
                {"track_id": 2, "frame_index": 0, "timestamp_seconds": 0.0, "state": "attentive"},
                {"track_id": 2, "frame_index": 30, "timestamp_seconds": 1.0, "state": "attentive"},
                {"track_id": 2, "frame_index": 60, "timestamp_seconds": 2.0, "state": "attentive"},
                {"track_id": 9, "frame_index": 90, "timestamp_seconds": 3.0, "state": "attentive"},
            ]
            path.write_text(
                "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
            )
            image = BytesIO()
            Image.new("RGB", (8, 8), "red").save(image, format="JPEG")
            live_records = [
                {
                    "track_id": track_id,
                    "frame_index": 60,
                    "timestamp_seconds": 2.0,
                    "recorded_at": "2026-01-01 10:00:00",
                    "state": "attentive",
                    "primary_state": "",
                    "evidence": [],
                    "face_jpeg": image.getvalue(),
                }
                for track_id in (1, 2)
            ]
            active_track_ids = [1, 2]
            frame_count = [1]
            camera_playing = SimpleNamespace(playing=True)

            class FakeProcessor:
                def __init__(self, **options):
                    self.client_id = options["client_id"]
                    self.signature = (
                        options["client_id"],
                        options["detector_model"],
                        options["emotion_model"],
                        options["identity_model"],
                        options["device"],
                        str(options["output_path"]),
                        options["language"],
                        options["detector_type"],
                        options["json_endpoint"],
                    )
                    self.is_closed = False

                def snapshot(self):
                    return {
                        "error": None,
                        "frame_count": frame_count[0],
                        "fps": 10.0,
                        "capture_width": 640,
                        "capture_height": 480,
                        "output_path": str(path),
                        "delivery": None,
                        "identity_reidentification": True,
                        "active_track_ids": tuple(active_track_ids),
                        "recent_records": live_records,
                    }

                def configure_calibration(self, track_id, phase):
                    pass

                def receive(self, frame):
                    return frame

                def close(self):
                    self.is_closed = True

            with (
                patch("streamlit_webrtc.webrtc_streamer", return_value=SimpleNamespace(
                    state=camera_playing
                )),
                patch("classroom_emotion.live_camera.BrowserCameraProcessor", FakeProcessor),
            ):
                app = AppTest.from_file(
                    str(Path(__file__).resolve().parents[1] / "dashboard.py"),
                    default_timeout=30,
                ).run()
                self.assertFalse(app.exception)
                self.assertEqual(app.metric[0].value, "3")
                self.assertEqual(app.metric[1].value, "6")
                distribution = app.dataframe[0].value
                self.assertEqual(distribution["观察记录"].sum(), 6)
                self.assertEqual(distribution["记录占比"].tolist(), ["100%"])
                initial_images = len(app.get("image"))

                app.menu_button(key="workspace_view_menu").click("student").run()
                self.assertEqual(app.menu_button(key="workspace_view_menu").label, "学生详情")
                self.assertEqual(
                    app.menu_button(key="workspace_view_menu").options,
                    ["课堂总览", "学生详情 :material/check:"],
                )
                self.assertEqual(app.session_state["student_detail_id_zh"], 1)
                self.assertTrue(any("学生 ID: 1" in item.value for item in app.markdown))
                self.assertGreater(len(app.get("image")), initial_images)
                self.assertFalse(app.session_state["student_detail_picker_open_zh"])
                app.button(key="student_detail_picker_button_zh").click().run()
                self.assertTrue(app.session_state["student_detail_picker_open_zh"])
                option_keys = [
                    f"student_detail_option_zh_{track_id}" for track_id in (1, 2, 9)
                ]
                self.assertTrue(all(app.button(key=key) for key in option_keys))
                self.assertFalse(
                    any(item.key == "student_detail_id_zh" for item in app.selectbox)
                )
                selected_detail_images = len(app.get("image"))
                app.button(key="student_detail_option_zh_2").click().run()
                self.assertFalse(app.exception)
                self.assertTrue(app.session_state["student_detail_picker_open_zh"])
                self.assertEqual(len(app.get("image")), selected_detail_images)
                self.assertEqual(app.session_state["student_detail_id_zh"], 2)
                self.assertTrue(any("学生 ID: 2" in item.value for item in app.markdown))
                self.assertTrue(any("认真听讲" in item.value for item in app.markdown))
                self.assertTrue(any("本次任务主要状态" in item.value for item in app.markdown))
                self.assertEqual(len(app.get("vega_lite_chart")), 1)

                with path.open("a", encoding="utf-8") as handle:
                    handle.write(
                        json.dumps(
                            {
                                "track_id": 2,
                                "frame_index": 90,
                                "timestamp_seconds": 3.0,
                                "state": "confusion_cue",
                            }
                        )
                        + "\n"
                    )
                app.run()
                self.assertFalse(app.exception)
                distribution_text = app.dataframe[0].value.to_string()
                self.assertIn("困惑", distribution_text)
                self.assertNotIn("线索", distribution_text)
                self.assertGreater(len(app.get("image")), initial_images)

                live_records[1]["state"] = "head_down_cue"
                live_records[1]["timestamp_seconds"] = 4.0
                live_records[1]["evidence"] = ["state_held"]
                app.run()
                self.assertFalse(app.exception)
                self.assertEqual(app.session_state["student_detail_id_zh"], 2)
                self.assertTrue(any("头部角度偏低" in item.value for item in app.markdown))
                self.assertFalse(any("线索" in item.value for item in app.markdown))
                overall_state = next(
                    item.value for item in app.markdown if "本次任务主要状态" in item.value
                )
                self.assertIn("认真听讲", overall_state)
                self.assertIn("60%", overall_state)
                sample_count = next(item for item in app.metric if item.label == "观察记录")
                self.assertEqual(sample_count.value, "5")
                active_track_ids.clear()
                app.run()
                self.assertFalse(app.exception)
                self.assertEqual(app.session_state["student_detail_id_zh"], 2)
                self.assertGreater(len(app.get("image")), initial_images)
                self.assertFalse(any(item.value == "暂无人脸图片。" for item in app.info))
                frame_count[0] = 0
                camera_playing.playing = False
                app.session_state["browser_camera_processor"].is_closed = True
                app.run()
                self.assertFalse(app.exception)
                self.assertEqual(app.session_state["student_detail_id_zh"], 2)
                self.assertEqual(len(app.get("vega_lite_chart")), 1)
                app.menu_button(key="workspace_view_menu").click("overview").run()
                self.assertEqual(app.menu_button(key="workspace_view_menu").label, "课堂总览")
                self.assertEqual(
                    app.menu_button(key="workspace_view_menu").options,
                    ["课堂总览 :material/check:", "学生详情"],
                )
                self.assertEqual(app.metric[0].value, "3")
                self.assertEqual(app.metric[1].value, "6")
                self.assertEqual(len(app.get("vega_lite_chart")), 1)

    def test_empty_dashboard_shows_overview_without_student_selector(self) -> None:
        from streamlit.testing.v1 import AppTest

        with patch(
            "streamlit_webrtc.webrtc_streamer",
            return_value=SimpleNamespace(state=SimpleNamespace(playing=False)),
        ):
            app = AppTest.from_file(
                str(Path(__file__).resolve().parents[1] / "dashboard.py"),
                default_timeout=30,
            ).run()

        self.assertFalse(app.exception)
        self.assertEqual(app.menu_button(key="workspace_view_menu").label, "课堂总览")
        self.assertEqual(app.menu_button(key="workspace_view_menu").options, ["课堂总览 :material/check:", "学生详情"])
        self.assertFalse(any(item.key == "student_detail_id_zh" for item in app.selectbox))

    def test_historical_detail_does_not_show_session_face(self) -> None:
        from streamlit.testing.v1 import AppTest

        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "results.jsonl"
            path.write_text(
                json.dumps(
                    {
                        "track_id": 2,
                        "frame_index": 60,
                        "timestamp_seconds": 2.0,
                        "state": "attentive",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            with patch(
                "streamlit_webrtc.webrtc_streamer",
                return_value=SimpleNamespace(state=SimpleNamespace(playing=False)),
            ):
                app = AppTest.from_file(
                    str(Path(__file__).resolve().parents[1] / "dashboard.py"),
                    default_timeout=30,
                ).run()
                app.text_input(key="browser_jsonl_path").set_value(str(path)).run()
                app.button(key="dashboard_save_settings").click().run()
                app.menu_button(key="workspace_view_menu").click("student").run()
                app.button(key="student_detail_picker_button_zh").click().run()
                app.button(key="student_detail_option_zh_2").click().run()

            self.assertFalse(app.exception)
            self.assertTrue(any("历史结果未保存人脸图片" in item.value for item in app.info))
            self.assertEqual(len(app.get("image")), 0)

    def test_workspace_headings_follow_language_selection(self) -> None:
        from streamlit.testing.v1 import AppTest

        with patch(
            "streamlit_webrtc.webrtc_streamer",
            return_value=SimpleNamespace(state=SimpleNamespace(playing=False)),
        ):
            app = AppTest.from_file(
                str(Path(__file__).resolve().parents[1] / "dashboard.py"),
                default_timeout=30,
            ).run()
            app.menu_button(key="dashboard_language_menu").click("English").run()

        self.assertFalse(app.exception)
        self.assertEqual(app.menu_button(key="workspace_view_menu").label, "Classroom overview")
        self.assertEqual(app.menu_button(key="workspace_view_menu").options, ["Classroom overview :material/check:", "Student details"])
        self.assertTrue(any("Smart classroom demo" in item.value for item in app.markdown))

    def test_header_menu_retains_data_source_and_refresh_settings(self) -> None:
        from streamlit.testing.v1 import AppTest

        with (
            tempfile.TemporaryDirectory() as temporary_directory,
            patch(
                "streamlit_webrtc.webrtc_streamer",
                return_value=SimpleNamespace(state=SimpleNamespace(playing=False)),
            ),
        ):
            app = AppTest.from_file(
                str(Path(__file__).resolve().parents[1] / "dashboard.py"),
                default_timeout=30,
            ).run()
            self.assertEqual(len(app.get("popover")), 1)
            self.assertTrue(app.button(key="dashboard_save_settings").disabled)
            self.assertTrue(app.button(key="dashboard_discard_settings").disabled)
            self.assertIsNotNone(app.menu_button(key="live_detector_type_menu"))
            self.assertIsNotNone(app.menu_button(key="live_camera_device_menu"))
            self.assertFalse(
                any(item.label == "自动刷新" for item in app.selectbox)
            )
            self.assertIsNotNone(app.text_input(key="live_identity_model"))
            self.assertIsNotNone(app.text_input(key="live_json_endpoint"))
            path = str(Path(temporary_directory) / "results.jsonl")
            app.text_input(key="browser_jsonl_path").set_value(path).run()
            app.menu_button(key="live_detector_type_menu").click("scrfd_2_5g").run()
            self.assertEqual(
                app.text_input(key="live_detector_model").value,
                "models/weights/scrfd_2.5g.onnx",
            )
            app.menu_button(key="dashboard_refresh_menu").click_index(2).run()
            self.assertEqual(
                app.session_state["dashboard_saved_settings"]["dashboard_refresh_seconds"], 1
            )
            app.button(key="dashboard_save_settings").click().run()
            self.assertEqual(
                app.session_state["dashboard_saved_settings"]["dashboard_refresh_seconds"], 5
            )

            self.assertFalse(app.exception)
            self.assertEqual(app.text_input(key="browser_jsonl_path").value, path)
            self.assertEqual(app.session_state["dashboard_refresh_seconds"], 5)
            self.assertTrue(app.button(key="dashboard_save_settings").disabled)
            app.menu_button(key="dashboard_refresh_menu").click_index(0).run()
            app.menu_button(key="live_detector_type_menu").click("yunet").run()
            app.text_input(key="live_emotion_model").set_value("unsaved.onnx").run()
            self.assertFalse(app.button(key="dashboard_discard_settings").disabled)
            app.button(key="dashboard_discard_settings").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state["dashboard_refresh_seconds"], 5)
            self.assertEqual(app.session_state["live_detector_type"], "scrfd_2_5g")
            self.assertEqual(
                app.text_input(key="live_detector_model").value,
                "models/weights/scrfd_2.5g.onnx",
            )
            self.assertNotEqual(app.text_input(key="live_emotion_model").value, "unsaved.onnx")
            self.assertTrue(app.button(key="dashboard_save_settings").disabled)
            self.assertTrue(app.button(key="dashboard_discard_settings").disabled)


if __name__ == "__main__":
    unittest.main()

# -*- coding: utf-8 -*-
"""
环节①② 与标注平台交互：Label Studio 公开 REST API 客户端
--------------------------------------------------
主题明确要求：「标注平台作为外部服务，只允许通过其公开 API 或预测后端协议交互」。
因此本模块只通过 HTTP REST 与 Label Studio 通信，绝不读写其数据库或内部文件。

提供能力：
- create_project          创建标注项目（含 labeling config）
- import_tasks            批量导入任务（冷启动 / 回流任务）
- attach_ml_backend       挂载 YOLO/PaddleOCR 预测后端（预标注）
- export_annotations      导出标注结果（供数据集版本快照使用）
- project_stats           待标注/已标注统计

认证方式：
- Personal Access Token (PAT)
- 自动刷新短期 Access Token
- 使用 Bearer 认证访问 REST API

演示容错：若 Label Studio 未启动，自动切换到 offline 契约镜像模式。
"""

import os
import time
import requests

import env_setup  # noqa: F401
import config as C
from utils import dump_json, load_json, now, append_ledger


# Label Studio 标注界面配置：矩形框 + 转录文本，类别 text_line
LABEL_CONFIG = """<View>
  <Image name="image" value="$image" zoom="true" zoomControl="true"/>
  <RectangleLabels name="label" toName="image" strokeWidth="2">
    <Label value="text_line" background="#2E86DE"/>
  </RectangleLabels>
  <TextArea name="transcript" toName="image" editable="true"
            perRegion="true" placeholder="识别文本（仅改错）"/>
</View>
"""

OFFLINE_DIR = os.path.join(C.DATA, "label_studio_offline")
OFFLINE_TASKS = os.path.join(OFFLINE_DIR, "tasks.json")
OFFLINE_ANNOTATIONS = os.path.join(OFFLINE_DIR, "annotations.json")


class LabelStudioClient:
    """Label Studio REST API 客户端（PAT 认证 + 离线契约镜像回退）。"""

    def __init__(self, url=None, token=None):
        self.url = (url or C.LABEL_STUDIO_URL).rstrip("/")
        self.token = token or C.LABEL_STUDIO_TOKEN

        # PAT 换取的短期 Access Token
        self._access_token = None
        self._token_expire_time = 0

        self.project_id = None
        self.online = False

        os.makedirs(OFFLINE_DIR, exist_ok=True)

        if not os.path.exists(OFFLINE_TASKS):
            dump_json([], OFFLINE_TASKS)

        if not os.path.exists(OFFLINE_ANNOTATIONS):
            dump_json([], OFFLINE_ANNOTATIONS)

        self.online = self._probe()

        print(
            f"[LabelStudio] 服务状态: "
            f"{'ONLINE ' + self.url if self.online else 'OFFLINE(契约镜像)'}"
        )

    # ---------- PAT 自动刷新 ----------

    def _refresh_access_token(self, force=False):
        """
        使用 PAT 换取短期 Access Token。

        Label Studio PAT:
            POST /api/token/refresh
            JSON: {"refresh": "<PAT>"}

        返回:
            {"access": "<access-token>"}
        """

        # 没有配置 Token
        if not self.token:
            raise RuntimeError(
                "未配置 LABEL_STUDIO_TOKEN，请先设置 Personal Access Token。"
            )

        # 如果缓存 Token 仍然有效，则直接复用
        if (
            not force
            and self._access_token
            and time.time() < self._token_expire_time - 30
        ):
            return self._access_token

        try:
            response = requests.post(
                self.url + "/api/token/refresh",
                json={"refresh": self.token},
                timeout=10
            )

            response.raise_for_status()

            result = response.json()

            access_token = result.get("access")

            if not access_token:
                raise RuntimeError(
                    "Label Studio Token 刷新接口未返回 access 字段。"
                )

            self._access_token = access_token

            # Label Studio Access Token 通常有效约 5 分钟。
            # 提前 30 秒刷新，避免请求过程中恰好过期。
            self._token_expire_time = time.time() + 240

            return self._access_token

        except requests.exceptions.RequestException as e:
            raise RuntimeError(
                f"Label Studio PAT 认证失败，无法获取 Access Token：{e}"
            ) from e

    # ---------- HTTP 请求头 ----------

    def _headers(self):
        """构造 Label Studio REST API 请求头。"""

        headers = {
            "Content-Type": "application/json"
        }

        if self.token:
            access_token = self._refresh_access_token()
            headers["Authorization"] = "Bearer " + access_token

        return headers

    # ---------- 统一请求 ----------

    def _request(self, method, path, **kwargs):
        """
        统一发送 REST API 请求。

        如果 Access Token 过期并返回 401，则强制刷新一次并重试。
        """

        url = self.url + path

        if "timeout" not in kwargs:
            kwargs["timeout"] = 30

        # 第一次请求
        response = requests.request(
            method,
            url,
            headers=self._headers(),
            **kwargs
        )

        # 如果 Access Token 失效，刷新后重试一次
        if response.status_code == 401 and self.token:
            self._refresh_access_token(force=True)

            response = requests.request(
                method,
                url,
                headers=self._headers(),
                **kwargs
            )

        response.raise_for_status()
        return response

    # ---------- 服务检测 ----------

    def _probe(self):
        """
        检查 Label Studio 服务及认证状态。

        注意：
        401 / 403 不代表认证成功，不能标记为 ONLINE。
        """

        try:
            if self.token:
                self._refresh_access_token()

            response = requests.get(
                self.url + "/api/projects",
                headers=self._headers(),
                timeout=5
            )

            return response.status_code == 200

        except Exception as e:
            print(f"[LabelStudio] 在线服务检测失败: {e}")
            return False

    # ---------- 项目 ----------

    def create_project(self, title="数据闭环-票据文本行标注"):

        if self.online:
            response = self._request(
                "POST",
                "/api/projects",
                json={
                    "title": title,
                    "label_config": LABEL_CONFIG
                },
                timeout=10
            )

            self.project_id = response.json()["id"]

        else:
            self.project_id = 1

            dump_json(
                {
                    "id": 1,
                    "title": title,
                    "label_config": LABEL_CONFIG
                },
                os.path.join(OFFLINE_DIR, "project.json")
            )

        append_ledger(
            "label_studio_api.jsonl",
            {
                "time": now(),
                "api": "POST /api/projects",
                "project": self.project_id,
                "mode": "online" if self.online else "offline"
            }
        )

        return self.project_id

    # ---------- 批量导入任务 ----------

    def import_tasks(self, tasks):
        """
        tasks:
        [
            {
                'data': {
                    'image': '/data/local-files/?d=...',
                    'id': ...
                },
                'predictions': [...]
            },
            ...
        ]
        """

        if self.project_id is None:
            self.create_project()

        if self.online:
            response = self._request(
                "POST",
                f"/api/projects/{self.project_id}/import",
                json=tasks,
                timeout=60
            )

            resp = response.json()

        else:
            store = load_json(OFFLINE_TASKS, [])

            existing = {
                task.get("data", {}).get("sample_id")
                for task in store
            }

            added = 0

            for task in tasks:
                sample_id = task.get("data", {}).get("sample_id")

                if sample_id in existing:
                    continue

                task = dict(task)
                task["id"] = len(store) + 1

                store.append(task)
                existing.add(sample_id)
                added += 1

            dump_json(store, OFFLINE_TASKS)

            resp = {"imported": added}

        append_ledger(
            "label_studio_api.jsonl",
            {
                "time": now(),
                "api": "POST /api/projects/{id}/import",
                "n_tasks": len(tasks),
                "resp": resp,
                "mode": "online" if self.online else "offline"
            }
        )

        return resp

    # ---------- 挂载预测后端 ----------

    def attach_ml_backend(self, ml_url=None):

        ml_url = ml_url or C.ML_BACKEND_URL

        payload = {
            "url": ml_url,
            "project": self.project_id,
            "title": "YOLO-PaddleOCR 预标注后端",
            "is_interactive": False
        }

        if self.online:
            try:
                response = self._request(
                    "POST",
                    "/api/ml",
                    json=payload,
                    timeout=10
                )

                resp = response.json()

            except Exception as e:
                resp = {"error": str(e)}

        else:
            dump_json(
                payload,
                os.path.join(OFFLINE_DIR, "ml_backend.json")
            )

            resp = {"status": "attached(offline-mirror)"}

        append_ledger(
            "label_studio_api.jsonl",
            {
                "time": now(),
                "api": "POST /api/ml",
                "payload": payload,
                "resp": resp
            }
        )

        return resp

    # ---------- 导出标注 ----------

    def export_annotations(self):
        """导出全部标注结果；离线模式读取契约镜像中的标注文件。"""

        if self.online:
            response = self._request(
                "GET",
                f"/api/projects/{self.project_id}/export",
                params={"exportType": "JSON"},
                timeout=60
            )

            data = response.json()

        else:
            data = load_json(OFFLINE_ANNOTATIONS, [])

        append_ledger(
            "label_studio_api.jsonl",
            {
                "time": now(),
                "api": "GET /api/projects/{id}/export",
                "n_exported": len(data),
                "mode": "online" if self.online else "offline"
            }
        )

        return data

    # ---------- 统计 ----------

    def project_stats(self):

        tasks = load_json(OFFLINE_TASKS, []) if not self.online else []

        ann = self.export_annotations()

        return {
            "total_tasks": (
                len(tasks)
                if not self.online
                else "see /api/projects/{id}"
            ),
            "annotated_tasks": len(ann),
            "pending": (
                max(0, len(tasks) - len(ann))
                if not self.online
                else None
            )
        }

    # ---------- 标注员「改错」模拟 ----------

    def write_annotations(self, annotations):
        """
        标注员只做改错：
        把预标注结果 + 少量人工修正写回离线契约镜像。

        在线模式下应由标注员在界面提交，
        此处仅用于自动化复现实验。
        """

        dump_json(annotations, OFFLINE_ANNOTATIONS)

        append_ledger(
            "label_studio_api.jsonl",
            {
                "time": now(),
                "api": "annotations submitted",
                "n": len(annotations)
            }
        )

        return len(annotations)


if __name__ == "__main__":

    cli = LabelStudioClient()

    print("project:", cli.create_project())

    print("attach ML:", cli.attach_ml_backend())

    print("stats:", cli.project_stats())

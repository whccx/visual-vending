#!/usr/bin/env python3
"""按 test.md 用 Java 业务侧提交 tests/video/no 下的视频，验证“柜中无此SKU”告警。

运行前设置 VISUAL_TEST_APP_ID、VISUAL_TEST_APP_SECRET 和 MYSQL_PWD。
用法：python3 scripts/test_video_no.py 1 2 3
逐个提交、轮询平台识别记录并输出结果与 worker 日志摘要。
"""

import base64
import json
import os
import subprocess
import sys
import time
import urllib.request

JAVA = "http://localhost:10070/openInterface/open/recognition/create"
CONTAINER_ID = "862337050531238"
VIDEO_URL = "http://host.docker.internal:8089/tests/video/no/{}.mp4"
POLL_INTERVAL = 10
POLL_TIMEOUT = 420


def mysql(sql: str) -> str:
    result = subprocess.run(
        ["docker", "exec", "-e", "MYSQL_PWD", "basedocker-mysql", "mysql", "-uroot",
         "-D", "foreign_visual_local", "-N", "-B", "-e", sql],
        capture_output=True, text=True, timeout=30,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip())
    return result.stdout.strip()


def cabinet_sku_ids() -> list[str]:
    rows = mysql(
        "SELECT DISTINCT ks_sku_id FROM open_sku WHERE is_del=0 AND sku_result=2 "
        f"AND gp_sku_id LIKE '{CONTAINER_ID}-%' AND ks_sku_id IS NOT NULL AND ks_sku_id != '';"
    )
    return [r for r in rows.splitlines() if r.strip()]


def submit(recog_id: str, sku_ids: list[str]) -> dict:
    body = json.dumps({
        "recogId": recog_id,
        "containerId": CONTAINER_ID,
        "resourceType": 1,
        "resourceUrls": [VIDEO_URL.format(recog_id.split("-")[2])],
        "skuIds": sku_ids,
        "notifyUrl": "http://host.docker.internal:8089/notify-test",
        "callbackUrl": "http://host.docker.internal:8089/callback-test",
    }).encode()
    request = urllib.request.Request(JAVA, data=body, method="POST")
    app_id = os.environ["VISUAL_TEST_APP_ID"]
    app_secret = os.environ["VISUAL_TEST_APP_SECRET"]
    token = base64.b64encode(f"{app_id}:{app_secret}".encode()).decode()
    request.add_header("Content-Type", "application/json")
    request.add_header("Authorization", f"Basic {token}")
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read())


def query_record(recog_id: str):
    rows = mysql(
        "SELECT id, ks_recog_id, state, recognition_result, comment FROM visual_recognition_record "
        f"WHERE is_del=0 AND merchant_recognition_id='{recog_id}' AND recognition_type='CABINET';"
    )
    if not rows:
        return None
    parts = [None if p == "NULL" else p for p in rows.split("\t")]
    record = {"id": parts[0], "ks_recog_id": parts[1], "state": parts[2],
              "result": parts[3], "comment": parts[4]}
    if record["result"]:
        record["result"] = json.loads(record["result"])
    return record


def worker_logs(recog_id: str) -> list[str]:
    result = subprocess.run(
        ["docker", "logs", "visual-vending-worker", "--since", "2h"],
        capture_output=True, text=True, timeout=60,
    )
    lines = []
    for line in (result.stdout + result.stderr).splitlines():
        if recog_id in line:
            lines.append(line.strip())
    return lines


def test_one(index: int, sku_ids: list[str]) -> dict:
    recog_id = f"test-no-{index}-{int(time.time())}"
    print(f"\n===== 视频 {index}.mp4 | recogId={recog_id} =====")
    response = submit(recog_id, sku_ids)
    print("提交响应:", json.dumps(response, ensure_ascii=False))
    if response.get("code") not in (200, "200", 10000, "10000"):
        return {"video": index, "submit_failed": response}

    started = time.time()
    record = None
    while time.time() - started < POLL_TIMEOUT:
        time.sleep(POLL_INTERVAL)
        record = query_record(recog_id)
        if record and record["state"] not in (None, "PROCESSING"):
            break
        print(f"  轮询 {int(time.time() - started)}s：state={record and record['state']}")
    if not record:
        print("  未找到平台识别记录")
        return {"video": index, "missing_record": True}
    result = record.get("result") or {}
    status = result.get("result", {}).get("status", {}) if isinstance(result, dict) else {}
    print(f"  平台 state={record['state']} | 识别状态 code={status.get('code')} {status.get('desc')}")
    comments = result.get("result", {}).get("comments") if isinstance(result, dict) else ""
    if comments:
        print(f"  comments={comments}")
    items = result.get("result", {}).get("result") if isinstance(result, dict) else None
    if items:
        print(f"  items={json.dumps(items, ensure_ascii=False)}")
    logs = worker_logs(recog_id)
    for line in logs[:30]:
        print("  [worker]", line[:220])
    return {"video": index, "state": record["state"], "status": status,
            "comments": comments, "ks_recog_id": record["ks_recog_id"]}


def main() -> None:
    indexes = [int(a) for a in sys.argv[1:]]
    if not indexes:
        print("用法：python3 scripts/test_video_no.py <视频编号...>")
        sys.exit(1)
    sku_ids = cabinet_sku_ids()
    print(f"柜子 {CONTAINER_ID} 商品库 SKU 共 {len(sku_ids)} 个")
    outcomes = []
    for index in indexes:
        outcomes.append(test_one(index, sku_ids))
    print("\n===== 汇总 =====")
    for item in outcomes:
        print(json.dumps(item, ensure_ascii=False))


if __name__ == "__main__":
    main()

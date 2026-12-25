"""Optional transport smoke test only. Never expose this anonymous broker."""

import asyncio
import sys
import hashlib
import json
from pathlib import Path

from amqtt.broker import Broker
from amqtt.client import MQTTClient


async def demo():
    broker = Broker(
        {
            "listeners": {"default": {"type": "tcp", "bind": "127.0.0.1:18883"}},
            "plugins": {
                "amqtt.plugins.authentication.AnonymousAuthPlugin": {
                    "allow_anonymous": True
                }
            },
        }
    )
    url = "mqtt://127.0.0.1:18883/"
    topic = "har/model/int8"
    root = Path(sys.argv[1])
    name = "17-int8.tflite"
    expected = json.loads((root / "deployment.json").read_text())["exports"][name][
        "sha256"
    ]
    await broker.start()
    try:
        sender, receiver = MQTTClient(), MQTTClient()
        await receiver.connect(url)
        await receiver.subscribe([(topic, 1)])
        await sender.connect(url)
        await sender.publish(topic, (root / name).read_bytes(), qos=1)
        msg = await receiver.deliver_message(timeout_duration=5)
        payload = msg.data
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError("Model mismatch")
        print(f"Received {len(payload)} bytes on {topic}, SHA-256 matched")
        await sender.disconnect()
        await receiver.disconnect()
    finally:
        await broker.shutdown()


if __name__ == "__main__":
    asyncio.run(asyncio.wait_for(demo(), 15))

import logging
import numpy as np
from PIL import Image
from io import BytesIO
import albumentations as A
from albumentations.pytorch import ToTensorV2
import asyncio
import tritonclient.http as httpclient
from faststream import FastStream
from faststream.redis import RedisBroker
from pydantic import BaseModel
from app_settings import get_config_value
from tokenizers import ByteLevelBPETokenizer
from faststream.redis import BinaryMessageFormatV1
import base64

logging.basicConfig(level=logging.INFO)

broker = RedisBroker(
    f"redis://{get_config_value('redis.host')}:{get_config_value('redis.port')}/0",
    message_format=BinaryMessageFormatV1
)
app = FastStream(broker)

triton_client = httpclient.InferenceServerClient(
    url=f"{get_config_value('triton.host')}:{get_config_value('triton.port')}"
)
caption_model_name = get_config_value('models.caption_model')
translate_model_name = get_config_value('models.translate_model')

transform = A.Compose([
    A.Resize(256, 256),
    A.CenterCrop(224, 224),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2()
])

tokenizer = ByteLevelBPETokenizer(
    get_config_value('tokenizers.vocab_path'),
    get_config_value('tokenizers.merges_path'),
    add_prefix_space=True
)


class ImageMessage(BaseModel):
    image: str
    corr_id: str
    lang: str = "ru"


def preprocess_image(img_bytes):
    img_bytes = base64.b64decode(img_bytes)
    img = Image.open(BytesIO(img_bytes)).convert("RGB")
    img_np = np.array(img)
    tensor = transform(image=img_np)['image'].unsqueeze(0)  # [1,3,224,224]
    img_np = tensor.numpy()
    return img_np


async def process_image(image_data: bytes):
    img_np = preprocess_image(image_data).astype(np.float32)

    inputs = [httpclient.InferInput('image', img_np.shape, "FP32")]
    inputs[0].set_data_from_numpy(img_np)
    outputs = [httpclient.InferRequestedOutput('output_ids')]

    response = triton_client.infer(model_name=caption_model_name, inputs=inputs, outputs=outputs)
    output_ids = response.as_numpy('output_ids')

    if output_ids.ndim == 2:
        output_ids = output_ids[0]
    ids = [int(x) for x in output_ids if int(x) >= 0]
    text = tokenizer.decode(ids).strip()
    return {
        "ids": ids,
        "text": text
    }


async def translate_text(text: str) -> str:
    triton_inputs = [httpclient.InferInput('text', [1, 1], "BYTES")]
    arr = np.array([[bytes(text, 'utf-8')]], dtype=object)
    triton_inputs[0].set_data_from_numpy(arr)
    triton_outputs = [httpclient.InferRequestedOutput('translated')]
    response = triton_client.infer(model_name=translate_model_name, inputs=triton_inputs, outputs=triton_outputs)
    arr = response.as_numpy('translated')
    translated = arr[0][0] if arr.ndim == 2 else arr[0]
    if isinstance(translated, bytes):
        translated = translated.decode('utf-8')
    elif isinstance(translated, np.generic):
        translated = str(translated)
    return translated


@broker.subscriber("image_queue")
@broker.publisher("processed_images")
async def handle_image(data: ImageMessage):
    logging.info(f"Received image, {len(data.image)} bytes, lang={data.lang}")
    caption = await process_image(data.image)
    caption["corr_id"] = data.corr_id

    if data.lang == "ru" and caption.get("text"):
        try:
            caption["text"] = await translate_text(caption["text"])
        except Exception as e:
            logging.error(f"Translate error: {e}")
            caption["text"] = "(Ошибка перевода)"

    return caption


@app.on_startup
async def startup():
    logging.info("FastStream app started and listening to Redis")


if __name__ == "__main__":
    asyncio.run(app.run())

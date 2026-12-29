import os
import asyncio
import uuid
import time
import shutil
import subprocess
from typing import List

import cv2
import numpy as np
import onnxruntime as ort

# ============================================================
# CUDA / ONNX
# ============================================================

try:
    ort.preload_dlls()
except Exception as e:
    print("DLL preload warning:", e)

providers = ort.get_available_providers()

print("=" * 60)
print("ONNX Runtime providers:")
print(providers)
print("=" * 60)

if "CUDAExecutionProvider" in providers:
    REMBG_PROVIDERS = [
        "CUDAExecutionProvider",
        "CPUExecutionProvider"
    ]
    print("CUDA GPU acceleration: ENABLED")
else:
    REMBG_PROVIDERS = [
        "CPUExecutionProvider"
    ]
    print("CUDA GPU acceleration: DISABLED")
    print("Using CPU.")


# ============================================================
# FASTAPI
# ============================================================

from fastapi import FastAPI, UploadFile, File, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.concurrency import run_in_threadpool


# ============================================================
# REMBG
# ============================================================

from rembg import remove, new_session


# ============================================================
# APP
# ============================================================

app = FastAPI()
inference_lock = asyncio.Lock()


# ============================================================
# DIRECTORIES
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

UPLOAD_DIR = os.path.join(
    BASE_DIR,
    "uploads"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "outputs"
)

TEMP_DIR = os.path.join(
    BASE_DIR,
    "temp"
)

TEMPLATES_DIR = os.path.join(
    BASE_DIR,
    "templates"
)

os.makedirs(
    UPLOAD_DIR,
    exist_ok=True
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

os.makedirs(
    TEMP_DIR,
    exist_ok=True
)


# ============================================================
# STATIC FILES
# ============================================================

app.mount(
    "/outputs",
    StaticFiles(
        directory=OUTPUT_DIR
    ),
    name="outputs"
)


# ============================================================
# TEMPLATES
# ============================================================

templates = Jinja2Templates(
    directory=TEMPLATES_DIR
)


# ============================================================
# REMBG MODEL
# ============================================================

REMBG_MODEL = "isnet-general-use"

print("=" * 60)
print("Loading rembg...")
print("Model:", REMBG_MODEL)
print("Providers:", REMBG_PROVIDERS)
print("=" * 60)

session = new_session(
    REMBG_MODEL,
    providers=REMBG_PROVIDERS
)

print("rembg model loaded.")
print("=" * 60)


# ============================================================
# FOREGROUND SETTINGS
# ============================================================

# IMPORTANT:
#
# Alpha matting is OFF because it can cut into thin
# foreground details.
#
IMAGE_ALPHA_MATTING = False
VIDEO_ALPHA_MATTING = False

# Keep rembg post-processing OFF.
POST_PROCESS_MASK = False

# Very small alpha expansion.
#
# 0 = no expansion
# 1 = small expansion
# 2 = stronger expansion
#
FOREGROUND_DILATION = 1

# Only remove almost invisible pixels.
ALPHA_CLEANUP_THRESHOLD = 1


# ============================================================
# RESULT -> RGBA
# ============================================================

def result_to_rgba(result):

    if isinstance(
        result,
        np.ndarray
    ):

        rgba = result

    elif isinstance(
        result,
        (bytes, bytearray)
    ):

        data = np.frombuffer(
            result,
            dtype=np.uint8
        )

        rgba = cv2.imdecode(
            data,
            cv2.IMREAD_UNCHANGED
        )

    else:

        rgba = np.asarray(
            result
        )

    if rgba is None:

        raise RuntimeError(
            "Could not decode rembg result."
        )

    rgba = np.asarray(
        rgba
    )

    # Grayscale
    if len(rgba.shape) == 2:

        rgba = cv2.cvtColor(
            rgba,
            cv2.COLOR_GRAY2RGBA
        )

    # RGB
    elif (
        len(rgba.shape) == 3
        and
        rgba.shape[2] == 3
    ):

        rgba = cv2.cvtColor(
            rgba,
            cv2.COLOR_RGB2RGBA
        )

    # Must be RGBA
    if (
        len(rgba.shape) != 3
        or
        rgba.shape[2] != 4
    ):

        raise RuntimeError(
            "rembg did not return RGBA."
        )

    if rgba.dtype != np.uint8:

        rgba = np.clip(
            rgba,
            0,
            255
        ).astype(
            np.uint8
        )

    return rgba


# ============================================================
# PROTECT FOREGROUND
# ============================================================

def protect_foreground(
    rgba,
    dilation=FOREGROUND_DILATION
):

    if rgba is None:

        raise RuntimeError(
            "Invalid RGBA image."
        )

    if (
        len(rgba.shape) != 3
        or
        rgba.shape[2] != 4
    ):

        raise RuntimeError(
            "Expected RGBA image."
        )

    result = rgba.copy()

    alpha = result[:, :, 3].copy()

    # Do NOT aggressively threshold alpha.
    #
    # This preserves soft edges, hair, fingers,
    # clothing edges, etc.

    alpha[
        alpha < ALPHA_CLEANUP_THRESHOLD
    ] = 0

    # Slightly expand the foreground.
    if dilation > 0:

        kernel_size = (
            dilation * 2
        ) + 1

        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (
                kernel_size,
                kernel_size
            )
        )

        alpha = cv2.dilate(
            alpha,
            kernel,
            iterations=1
        )

    result[:, :, 3] = alpha

    return result


# ============================================================
# IMAGE BACKGROUND REMOVAL
# ============================================================

def remove_background_image(
    image_bytes
):

    result = remove(
        image_bytes,

        session=session,

        alpha_matting=IMAGE_ALPHA_MATTING,

        post_process_mask=POST_PROCESS_MASK
    )

    rgba = result_to_rgba(
        result
    )

    rgba = protect_foreground(
        rgba
    )

    success, encoded = cv2.imencode(
        ".png",
        rgba
    )

    if not success:

        raise RuntimeError(
            "Could not encode PNG."
        )

    return encoded.tobytes()


# ============================================================
# HOME
# ============================================================

@app.get("/")
async def home(
    request: Request
):

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={}
    )


# ============================================================
# PROCESS IMAGE
# ============================================================

def process_image(
    input_path,
    output_path
):

    print(
        "Processing image:",
        input_path
    )

    with open(
        input_path,
        "rb"
    ) as f:

        image_bytes = f.read()

    result = remove_background_image(
        image_bytes
    )

    with open(
        output_path,
        "wb"
    ) as f:

        f.write(result)

    print(
        "Image saved:",
        output_path
    )


# ============================================================
# PROCESS VIDEO
# ============================================================

def process_video_frames(
    input_path,
    frames_dir
):

    os.makedirs(
        frames_dir,
        exist_ok=True
    )

    cap = cv2.VideoCapture(
        input_path
    )

    if not cap.isOpened():

        raise RuntimeError(
            "Could not open video."
        )

    fps = cap.get(
        cv2.CAP_PROP_FPS
    )

    if not fps or fps <= 0:

        fps = 30.0

    width = int(
        cap.get(
            cv2.CAP_PROP_FRAME_WIDTH
        )
    )

    height = int(
        cap.get(
            cv2.CAP_PROP_FRAME_HEIGHT
        )
    )

    print(
        f"Video: {width}x{height} @ {fps} FPS"
    )

    frame_count = 0

    while True:

        success, frame = cap.read()

        if not success:

            break

        # BGR -> RGB
        frame_rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        # Remove background
        result = remove(
            frame_rgb,

            session=session,

            alpha_matting=VIDEO_ALPHA_MATTING,

            post_process_mask=POST_PROCESS_MASK
        )

        # Convert to RGBA
        rgba = result_to_rgba(
            result
        )

        # Protect foreground
        rgba = protect_foreground(
            rgba
        )

        # RGBA -> BGRA
        bgra = cv2.cvtColor(
            rgba,
            cv2.COLOR_RGBA2BGRA
        )

        output_frame = os.path.join(
            frames_dir,
            f"{frame_count:08d}.png"
        )

        success_write = cv2.imwrite(
            output_frame,
            bgra
        )

        if not success_write:

            raise RuntimeError(
                f"Could not write frame {frame_count}"
            )

        frame_count += 1

        if frame_count % 30 == 0:

            print(
                f"Processed {frame_count} frames"
            )

    cap.release()

    print(
        "Total frames:",
        frame_count
    )

    return {
        "fps": fps,
        "width": width,
        "height": height,
        "frames": frame_count
    }


# ============================================================
# ENCODE TRANSPARENT WEBM
# ============================================================

def encode_transparent_webm(
    frames_dir,
    output_path,
    fps
):

    ffmpeg = shutil.which(
        "ffmpeg"
    )

    if ffmpeg is None:

        raise RuntimeError(
            "FFmpeg is not installed or not in PATH."
        )

    input_pattern = os.path.join(
        frames_dir,
        "%08d.png"
    )

    command = [
        ffmpeg,

        "-y",

        "-framerate",
        str(fps),

        "-i",
        input_pattern,

        "-c:v",
        "libvpx-vp9",

        "-pix_fmt",
        "yuva420p",

        "-crf",
        "18",

        "-b:v",
        "0",

        output_path
    ]

    print(
        "Encoding transparent WebM..."
    )

    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )

    if result.returncode != 0:

        print(
            result.stderr
        )

        raise RuntimeError(
            "FFmpeg encoding failed."
        )

    print(
        "WebM saved:",
        output_path
    )


# ============================================================
# PROCESS API
# ============================================================

@app.post("/process")
async def process(
    media: List[UploadFile] = File(...)
):

    if len(media) > 10:

        return JSONResponse(
            content={
                "error":
                "Maximum 10 files allowed"
            },
            status_code=400
        )

    start = time.time()

    results = []

    for file in media:

        file_id = str(
            uuid.uuid4()
        )

        filename = (
            file.filename
            or
            "file"
        )

        extension = os.path.splitext(
            filename
        )[1].lower()

        input_path = os.path.join(
            UPLOAD_DIR,
            file_id + extension
        )

        try:

            content = await file.read()

            with open(
                input_path,
                "wb"
            ) as f:

                f.write(content)

        except Exception as e:

            results.append(
                {
                    "type": "error",
                    "filename": filename,
                    "error": str(e)
                }
            )

            continue


        # ====================================================
        # IMAGE
        # ====================================================

        if (
            file.content_type
            and
            file.content_type.startswith(
                "image/"
            )
        ):

            output_path = os.path.join(
                OUTPUT_DIR,
                file_id + ".png"
            )

            try:

                async with inference_lock:
                    await run_in_threadpool(process_image, input_path, output_path)

                results.append(
                    {
                        "type": "image",
                        "url":
                        "/outputs/"
                        + file_id
                        + ".png"
                    }
                )

            except Exception as e:

                print(
                    "IMAGE ERROR:",
                    repr(e)
                )

                results.append(
                    {
                        "type": "image",
                        "error": str(e)
                    }
                )


        # ====================================================
        # VIDEO
        # ====================================================

        elif (
            file.content_type
            and
            file.content_type.startswith(
                "video/"
            )
        ):

            frames_dir = os.path.join(
                TEMP_DIR,
                file_id
            )

            output_path = os.path.join(
                OUTPUT_DIR,
                file_id + ".webm"
            )

            try:

                print(
                    "Processing video:",
                    filename
                )

                async with inference_lock:
                    video_info = await run_in_threadpool(process_video_frames, input_path, frames_dir)
                    await run_in_threadpool(encode_transparent_webm, frames_dir, output_path, video_info["fps"])

                results.append(
                    {
                        "type": "video",
                        "url":
                        "/outputs/"
                        + file_id
                        + ".webm",
                        "fps":
                        video_info["fps"],
                        "frames":
                        video_info["frames"]
                    }
                )

            except Exception as e:

                print(
                    "VIDEO ERROR:",
                    repr(e)
                )

                results.append(
                    {
                        "type": "video",
                        "error": str(e)
                    }
                )

            finally:

                if os.path.exists(
                    frames_dir
                ):

                    shutil.rmtree(
                        frames_dir,
                        ignore_errors=True
                    )


        # ====================================================
        # UNSUPPORTED
        # ====================================================

        else:

            results.append(
                {
                    "type": "error",
                    "filename": filename,
                    "error":
                    "Unsupported file type"
                }
            )


        # ====================================================
        # DELETE UPLOAD
        # ====================================================

        try:

            if os.path.exists(
                input_path
            ):

                os.remove(
                    input_path
                )

        except Exception as e:

            print(
                "Upload cleanup error:",
                repr(e)
            )


    # ========================================================
    # RESPONSE
    # ========================================================

    elapsed = (
        time.time() - start
    )

    return JSONResponse(
        content={
            "files": results,
            "time":
            f"{elapsed:.2f} seconds"
        }
    )


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/health")
async def health():

    return {
        "status": "ok",
        "model": REMBG_MODEL,
        "providers": providers,
        "cuda":
        "CUDAExecutionProvider"
        in providers
    }
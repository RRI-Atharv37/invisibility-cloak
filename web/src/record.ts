const MIME_CHOICES = [
  "video/mp4;codecs=avc1.42E01F",
  "video/webm;codecs=vp9",
  "video/webm;codecs=vp8",
  "video/webm",
];
const BITS_PER_SECOND = 8_000_000;
const CHUNK_MS = 1000;

export function pickRecorderMime(): string | null {
  if (!("MediaRecorder" in window) || !("captureStream" in HTMLCanvasElement.prototype)) {
    return null;
  }
  return MIME_CHOICES.find((mime) => MediaRecorder.isTypeSupported(mime)) ?? null;
}

export interface Recorder {
  stop(): Promise<Blob>;
}

export function startRecording(canvas: HTMLCanvasElement, mime: string): Recorder {
  const stream = canvas.captureStream(30);
  const recorder = new MediaRecorder(stream, {
    mimeType: mime,
    videoBitsPerSecond: BITS_PER_SECOND,
  });
  const chunks: Blob[] = [];
  recorder.ondataavailable = (event) => {
    chunks.push(event.data);
  };
  recorder.start(CHUNK_MS);
  return {
    stop: () =>
      new Promise((resolve) => {
        recorder.onstop = () => {
          stream.getTracks().forEach((track) => {
            track.stop();
          });
          resolve(new Blob(chunks, { type: mime }));
        };
        recorder.stop();
      }),
  };
}

/** Hands a file to the browser's normal download handling; it never leaves the device. */
export function download(blob: Blob, extension: string): void {
  const link = document.createElement("a");
  const url = URL.createObjectURL(blob);
  link.href = url;
  link.download = `invisibility-cloak-${timestamp()}.${extension}`;
  link.click();
  URL.revokeObjectURL(url);
}

/** Must be called in the same task as the draw: the canvas does not keep its picture. */
export function saveStill(canvas: HTMLCanvasElement): Promise<void> {
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (!blob) {
        reject(new Error("The browser could not encode the picture"));
        return;
      }
      download(blob, "png");
      resolve();
    }, "image/png");
  });
}

function timestamp(): string {
  const now = new Date();
  const two = (n: number) => String(n).padStart(2, "0");
  const date = `${now.getFullYear()}${two(now.getMonth() + 1)}${two(now.getDate())}`;
  return `${date}-${two(now.getHours())}${two(now.getMinutes())}${two(now.getSeconds())}`;
}

export type CameraFailure = "denied" | "notfound" | "inuse" | "insecure" | "other";

export type CameraResult =
  { ok: true; video: HTMLVideoElement; stream: MediaStream } | { ok: false; reason: CameraFailure };

const CONSTRAINTS: MediaStreamConstraints = {
  video: {
    width: { ideal: 1280 },
    height: { ideal: 720 },
    frameRate: { ideal: 30 },
    facingMode: "user",
  },
  audio: false,
};

const FAILURES: Record<string, CameraFailure> = {
  NotAllowedError: "denied",
  NotFoundError: "notfound",
  OverconstrainedError: "notfound",
  NotReadableError: "inuse",
};

export async function openCamera(): Promise<CameraResult> {
  if (!window.isSecureContext) return { ok: false, reason: "insecure" };
  let stream: MediaStream | null = null;
  try {
    stream = await navigator.mediaDevices.getUserMedia(CONSTRAINTS);
    const video = document.createElement("video");
    video.muted = true;
    video.playsInline = true;
    video.srcObject = stream;
    await video.play();
    return { ok: true, video, stream };
  } catch (error) {
    if (!(error instanceof DOMException)) throw error;
    stream?.getTracks().forEach((track) => {
      track.stop();
    });
    return { ok: false, reason: FAILURES[error.name] ?? "other" };
  }
}

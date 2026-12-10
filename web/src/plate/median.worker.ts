export interface MedianRequest {
  type: "median";
  width: number;
  height: number;
  frames: ArrayBuffer[];
}

export type MedianReply =
  | { type: "progress"; done: number; total: number }
  | { type: "result"; width: number; height: number; rgba: ArrayBuffer };

self.onmessage = (event: MessageEvent<MedianRequest>) => {
  const { width, height, frames } = event.data;
  const views = frames.map((buffer) => new Uint8ClampedArray(buffer));
  const out = new Uint8ClampedArray(width * height * 4);
  const values = new Uint8Array(views.length);
  const middle = views.length >> 1;
  const step = Math.ceil(out.length / 10);

  for (let i = 0; i < out.length; i++) {
    if (i % 4 === 3) {
      out[i] = 255;
    } else {
      // Insertion sort: for 15 values it beats the built-in sort by a wide margin.
      for (let n = 0; n < views.length; n++) {
        const value = views[n]?.[i] ?? 0;
        let j = n - 1;
        while (j >= 0 && (values[j] ?? 0) > value) {
          values[j + 1] = values[j] ?? 0;
          j--;
        }
        values[j + 1] = value;
      }
      out[i] = values[middle] ?? 0;
    }
    if (i % step === step - 1) reply({ type: "progress", done: i + 1, total: out.length });
  }
  reply({ type: "result", width, height, rgba: out.buffer }, [out.buffer]);
};

function reply(message: MedianReply, transfer: Transferable[] = []): void {
  postMessage(message, { transfer });
}

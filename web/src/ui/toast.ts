import { element } from "./dom";

const SHOWN_MS = 3000;

export function createToaster(root: HTMLElement): (message: string) => void {
  const region = element("div", { class: "toasts", role: "status" });
  root.append(region);
  return (message) => {
    const toast = element("p", {}, message);
    region.append(toast);
    setTimeout(() => {
      toast.remove();
    }, SHOWN_MS);
  };
}

import { startApp } from "./app";
import "./styles.css";
import { legalPage } from "./ui/legalPage";

const root = document.getElementById("app");
if (root) {
  const demo = document.createElement("div");
  demo.className = "demo";
  root.append(demo);
  let page: HTMLElement | null = null;
  let started = false;

  const route = () => {
    page?.remove();
    page = legalPage(location.hash);
    // Hidden, not torn down: a running camera survives a visit to a policy page.
    demo.hidden = page !== null;
    if (page) {
      root.append(page);
      scrollTo(0, 0);
    } else if (!started) {
      started = true;
      startApp(demo);
    }
  };
  addEventListener("hashchange", route);
  route();
}

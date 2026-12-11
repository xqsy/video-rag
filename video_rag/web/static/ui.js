export const elements = Object.fromEntries([
  "notifications", "tab-chat", "tab-library",
  "workspace-title", "workspace-header", "library-title", "video-select", "selected-video-title", "video-player", "video-frame", "video-empty",
  "video-picker", "video-picker-panel", "video-picker-search", "video-picker-list",
  "video-empty-title", "video-empty-text", "youtube-player", "youtube-link",
  "workspace-grid", "viewer", "viewer-toolbar", "group-panel", "chat-panel",
  "moment-dialog", "moment-title", "moment-choices", "moment-videos",
  "inline-moment", "inline-moment-title", "inline-moment-player", "inline-moment-link", "inline-moment-error", "close-inline-moment",
  "library-chat-list", "library-chat-status", "new-library-chat", "library-chat-menu",
  "rename-library-chat", "delete-library-chat", "delete-chat-dialog", "delete-chat-details", "delete-chat-form",
  "rename-chat-dialog", "rename-chat-form", "rename-chat-input",
  "summary-panel", "chat-title",
  "generate-summary", "summary-content", "summary-feedback",
  "chat-empty", "chat-empty-title", "chat-empty-text", "question-suggestions", "chat-activity",
  "chat-error", "chat-messages", "chat-form", "question-input", "clear-chat", "add-dialog",
  "add-feedback", "upload-form", "upload-file", "upload-mode", "upload-mode-field", "upload-profile",
  "upload-language", "upload-collection-field", "upload-collection-title", "youtube-form",
  "youtube-url", "collection-list", "collections-empty", "collection-form",
  "collection-editor", "collection-title", "collection-videos", "collection-error",
  "library-list", "library-title-search", "library-empty", "chat-message-template", "library-card-template", "video-preview-template",
  "library-all-videos", "library-list-title", "library-discuss-collection", "library-collection-empty",
  "library-watch-panel", "library-watch-title", "close-library-watch", "library-watch-error", "library-open-video-chat",
  "library-video-player", "library-youtube-player", "library-youtube-link",
].map((id) => [id.replace(/-([a-z])/g, (_, letter) => letter.toUpperCase()), document.getElementById(id)]));

export const videoFilters = new Map(Array.from(document.querySelectorAll("[data-video-filter]"), (input) => [
  document.getElementById(input.getAttribute("aria-controls")), input,
]));

export function showText(target, text) {
  target.textContent = text;
  target.classList.toggle("hidden", !text);
}

export function notify(message, isError = false, details = "", action = null) {
  const toast = document.createElement("article");
  toast.className = isError ? "notification error" : "notification";
  if (action?.target) toast.dataset.notificationTarget = action.target;
  const copy = document.createElement(action ? "button" : "div");
  const text = document.createElement("strong");
  text.textContent = message;
  copy.append(text);
  if (details) {
    const body = document.createElement("span");
    body.className = "notification-detail";
    body.textContent = details;
    copy.append(body);
  }
  if (action) {
    copy.type = "button";
    copy.className = "notification-action";
    const label = document.createElement("span");
    label.className = "notification-label";
    label.textContent = action.label;
    copy.append(label);
    copy.addEventListener("click", async () => {
      toast.remove();
      try {
        await action.run();
      } catch {
        notify("Не удалось открыть уведомление.", true);
      }
    });
  }
  const close = document.createElement("button");
  close.type = "button";
  close.className = "close-button";
  close.setAttribute("aria-label", "Закрыть уведомление");
  close.textContent = "×";
  close.addEventListener("click", () => toast.remove());
  toast.append(copy, close);
  elements.notifications.append(toast);
  if (elements.notifications.children.length > 3) elements.notifications.firstElementChild.remove();
  const duration = action ? 12000 : isError ? 9000 : 5500;
  function expire() {
    if (!toast.isConnected) return;
    if (document.hidden || toast.matches(":hover") || toast.contains(document.activeElement)) {
      window.setTimeout(expire, duration);
    } else {
      toast.remove();
    }
  }
  window.setTimeout(expire, duration);
}

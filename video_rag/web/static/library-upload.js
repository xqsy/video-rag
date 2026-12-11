import { actionError, apiJson } from "./api.js";
import { state } from "./state.js";
import { elements, notify, showText } from "./ui.js";

export function createLibraryUpload({ selectTab, revealVideoInLibrary, refreshAfterMutation }) {
  const sourceButtons = document.querySelectorAll("[data-source]");

  function openAddDialog() {
    if (!state.adding) showText(elements.addFeedback, "");
    elements.addDialog.showModal();
  }

  function selectAddSource(source) {
    const files = source === "files";
    elements.uploadForm.classList.toggle("hidden", !files);
    elements.youtubeForm.classList.toggle("hidden", files);
    sourceButtons.forEach((button) => button.setAttribute("aria-pressed", String(button.dataset.source === source)));
    showText(elements.addFeedback, "");
  }

  async function addToLibrary(form, add, fallback, pending) {
    if (state.adding) return;
    const submit = form.querySelector("button[type='submit']");
    state.adding = true;
    submit.disabled = true;
    sourceButtons.forEach((button) => { button.disabled = true; });
    elements.addFeedback.classList.remove("error");
    showText(elements.addFeedback, pending);
    try {
      const added = await add();
      const videos = Array.isArray(added) ? added : [added];
      for (const video of videos) state.acceptedVideos.set(video.video_id, video);
      form.reset();
      updateUploadMode();
      showText(elements.addFeedback, "");
      if (elements.addDialog.open) {
        elements.addDialog.close();
        selectTab("library", true);
      }
      notify(
        videos.length > 1 ? "Файлы загружены" : (form === elements.youtubeForm ? "Видео добавлено" : "Файл загружен"),
        false, videos.length === 1 ? videos[0].title : "Видео в очереди на обработку.",
        { label: "Показать в библиотеке", run: () => revealVideoInLibrary(videos[0].video_id) },
      );
      await refreshAfterMutation();
    } catch (error) {
      const message = actionError(error, fallback);
      elements.addFeedback.classList.add("error");
      showText(elements.addFeedback, message);
      if (!elements.addDialog.open) notify(message, true);
    } finally {
      state.adding = false;
      submit.disabled = false;
      sourceButtons.forEach((button) => { button.disabled = false; });
    }
  }

  function submitUpload(event) {
    event.preventDefault();
    const files = Array.from(elements.uploadFile.files);
    const grouping = files.length > 1 && elements.uploadMode.value === "collection";
    const title = grouping ? elements.uploadCollectionTitle.value.trim() : "";
    if (grouping && !title) {
      elements.addFeedback.classList.add("error");
      showText(elements.addFeedback, "Укажите название подборки.");
      elements.uploadCollectionTitle.focus();
      return;
    }
    if (!files.length) return;
    const body = new FormData();
    files.forEach((file) => body.append("files", file));
    body.append("collection_title", title);
    body.append("profile", elements.uploadProfile.value);
    body.append("language", elements.uploadLanguage.value.trim());

    addToLibrary(elements.uploadForm, () => apiJson("/api/videos/batch", { method: "POST", body }),
      "Не удалось загрузить файлы. Проверьте выбранные файлы и попробуйте снова.", "Добавляю файлы…");
  }

  function updateUploadMode() {
    const multiple = elements.uploadFile.files.length > 1;
    const grouping = multiple && elements.uploadMode.value === "collection";
    elements.uploadModeField.classList.toggle("hidden", !multiple);
    elements.uploadCollectionField.classList.toggle("hidden", !grouping);
    elements.uploadCollectionTitle.required = grouping;
  }

  function submitYouTube(event) {
    event.preventDefault();
    const body = JSON.stringify({ url: elements.youtubeUrl.value });
    addToLibrary(elements.youtubeForm, () => apiJson("/api/videos/youtube", {
      method: "POST", headers: { "Content-Type": "application/json" }, body,
    }), "Не удалось добавить видео. Проверьте ссылку и попробуйте снова.", "Добавляю видео с YouTube…");
  }

  function bindEvents() {
    document.querySelectorAll("[data-add-video]").forEach((button) => button.addEventListener("click", openAddDialog));
    sourceButtons.forEach((button) => button.addEventListener("click", () => selectAddSource(button.dataset.source)));
    elements.uploadForm.addEventListener("submit", submitUpload);
    elements.youtubeForm.addEventListener("submit", submitYouTube);
    elements.uploadFile.addEventListener("change", updateUploadMode);
    elements.uploadMode.addEventListener("change", updateUploadMode);
    elements.uploadForm.addEventListener("input", () => { if (!state.adding) showText(elements.addFeedback, ""); });
    elements.youtubeForm.addEventListener("input", () => { if (!state.adding) showText(elements.addFeedback, ""); });
  }

  return { bindEvents };
}

import { actionError, apiJson } from "./api.js";
import { videoFileError } from "./library-upload.js";
import { state } from "./state.js";
import { elements, notify } from "./ui.js";

export function createVideoActions({ onVideoDeleted, revealVideoInLibrary, refreshAfterMutation }) {
  async function downloadTranscript(url, filename) {
    try {
      const response = await fetch(url);
      if (response.status === 404) {
        notify("Расшифровка пока недоступна. Дождитесь обработки видео или повторите её.", true);
        return;
      }
      if (!response.ok) throw new Error();
      const file = URL.createObjectURL(await response.blob());
      const link = document.createElement("a");
      link.href = file;
      link.download = filename;
      link.click();
      window.setTimeout(() => URL.revokeObjectURL(file), 1000);
    } catch {
      notify("Не удалось скачать файл. Попробуйте ещё раз.", true);
    }
  }

  function updateVideoActions(card, busy) {
    if (!card) return;
    card.setAttribute("aria-busy", String(busy));
    for (const button of card.querySelectorAll(".retry-button, .original-button, .reindex-button, .topic-button")) {
      button.disabled = busy;
    }
    const deleteButton = card.querySelector(".delete-button");
    deleteButton.disabled = busy || card.querySelector(".library-status")?.classList.contains("processing") === true;
  }

  async function runVideoAction(video, action, errorMessage, notificationAction = null) {
    const { video_id: id } = video;
    if (state.videoActions.has(id)) return;
    const findCard = () => Array.from(elements.libraryList.children).find((card) => card.dataset.videoId === id);
    state.videoActions.add(id);
    updateVideoActions(findCard(), true);
    try {
      const message = await action();
      notify(message, false, notificationAction ? video.title : "", notificationAction);
      await refreshAfterMutation();
    } catch (error) {
      notify(actionError(error, errorMessage), true);
    } finally {
      state.videoActions.delete(id);
      updateVideoActions(findCard(), false);
    }
  }

  function retryVideo(video, profile) {
    return runVideoAction(video, async () => {
      await apiJson(`/api/videos/${encodeURIComponent(video.video_id)}/retry`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ profile, ...(video.youtube_id ? { allow_audio_download: true } : {}) }),
      });
      return "Видео снова в очереди на обработку.";
    }, "Не удалось повторить обработку. Попробуйте ещё раз.");
  }

  function uploadOriginal(video) {
    const input = document.createElement("input");
    input.type = "file";
    input.accept = elements.uploadFile.accept;
    input.addEventListener("change", () => {
      if (!input.files.length) return;
      const error = videoFileError(input.files[0]);
      if (error) return notify(error, true);
      const body = new FormData();
      body.append("file", input.files[0]);
      runVideoAction(video, async () => {
        await apiJson(`/api/videos/${encodeURIComponent(video.video_id)}/original`, { method: "POST", body });
        return "Исходный файл добавлен. Видео готовится к просмотру.";
      }, "Не удалось добавить исходный файл. Проверьте файл и попробуйте ещё раз.", {
        label: "Показать в библиотеке", run: () => revealVideoInLibrary(video.video_id),
      });
    });
    input.click();
  }

  function categorizeVideo(video, pathname) {
    return runVideoAction(video, async () => {
      const collection = await apiJson(`${pathname}/topic`, { method: "POST" });
      return `Видео добавлено в подборку «${collection.title}».`;
    }, "Не удалось подобрать тему. Попробуйте ещё раз.");
  }

  function deleteVideo(video, pathname) {
    if (!window.confirm(`Удалить «${video.title}» из библиотеки?`)) return;
    return runVideoAction(video, async () => {
      await apiJson(pathname, { method: "DELETE" });
      onVideoDeleted(video.video_id);
      return "Видео удалено.";
    }, "Не удалось удалить видео. Попробуйте ещё раз.");
  }

  return { categorizeVideo, deleteVideo, downloadTranscript, retryVideo, updateVideoActions, uploadOriginal };
}

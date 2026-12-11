import { formatDuration, pauseVideoPlayer, renderVideoPlayer } from "./player.js";
import { state } from "./state.js";
import { elements, showText } from "./ui.js";
import { canWatchVideo, filterVideoList, videoPreview } from "./video-list.js";

export function createLibraryCatalog(
  currentCollection,
  { categorizeVideo, deleteVideo, downloadTranscript, retryVideo, updateVideoActions, uploadOriginal },
) {
  const libraryPlayer = {
    file: elements.libraryVideoPlayer, youtube: elements.libraryYoutubePlayer, link: elements.libraryYoutubeLink,
    onError: (message) => showText(elements.libraryWatchError, message), session: null,
  };

  function renderLibraryWatch() {
    const video = state.videos.find((item) => item.video_id === state.libraryVideoId);
    const open = canWatchVideo(video);
    elements.libraryWatchPanel.classList.toggle("hidden", !open);
    if (open) elements.libraryWatchTitle.textContent = video.title;
    renderVideoPlayer(open ? video : null, libraryPlayer);
    for (const card of elements.libraryList.children) {
      const active = open && card.dataset.videoId === video.video_id;
      card.querySelector(".watch-video-button").setAttribute("aria-current", String(active));
    }
  }

  function watchLibraryVideo(id) {
    const video = state.videos.find((item) => item.video_id === id);
    if (!canWatchVideo(video)) return;
    state.libraryVideoId = id;
    showText(elements.libraryWatchError, "");
    renderLibraryWatch();
    const session = libraryPlayer.session;
    if (session?.ready) session.player.playVideo();
    else if (session) session.autoplay = true;
    else libraryPlayer.file.play().catch(() => {});
    elements.libraryWatchPanel.scrollIntoView({ block: "nearest" });
    elements.libraryWatchTitle.focus({ preventScroll: true });
  }

  function bindEvents() {
    elements.libraryVideoPlayer.addEventListener("error", () => {
      if (elements.libraryVideoPlayer.hasAttribute("src")) {
        libraryPlayer.onError("Не удалось воспроизвести файл.");
      }
    });
    elements.closeLibraryWatch.addEventListener("click", () => {
      const id = state.libraryVideoId;
      state.libraryVideoId = null;
      renderLibraryWatch();
      const card = Array.from(elements.libraryList.children)
        .find((row) => row.dataset.videoId === id && !row.classList.contains("hidden"));
      (card?.querySelector(".watch-video-button") || elements.libraryListTitle).focus();
    });
  }

  function videoProblem(video) {
    if (video.status !== "failed") return "";
    const message = video.error || "";
    const helpful = [
      "Речь не распознана.",
      "YouTube ограничил",
      "YouTube не предоставил",
      "Не удалось получить данные с YouTube",
      "Нет доступных субтитров",
      "Оригинальный звук недоступен",
    ];
    if (helpful.some((prefix) => message.startsWith(prefix))) return message;
    if (video.youtube_id) return "Не удалось подготовить видео YouTube. Повторите попытку или добавьте исходный файл.";
    if (message.startsWith("Source file not found:")) return "Исходный файл недоступен. Добавьте видео заново.";
    return "Проверьте, что файл воспроизводится, и попробуйте снова.";
  }

  function renderLibrary() {
    const collection = currentCollection();
    if (!collection && state.libraryCollectionId !== null) {
      state.libraryCollectionId = null;
      localStorage.removeItem("libraryCollectionId");
    }
    const byId = new Map(state.videos.map((video) => [video.video_id, video]));
    const videos = collection
      ? collection.video_ids.map((id) => byId.get(id)).filter(Boolean)
      : state.videos;
    if (state.libraryVideoId && !videos.some((video) => video.video_id === state.libraryVideoId)) {
      state.libraryVideoId = null;
    }
    elements.libraryListTitle.textContent = collection?.title || "Все видео";
    elements.libraryAllVideos.setAttribute("aria-current", String(!collection));
    for (const button of elements.collectionList.querySelectorAll("button")) {
      button.setAttribute("aria-current", String(Number(button.dataset.collectionId) === collection?.collection_id));
    }
    elements.libraryDiscussCollection.classList.toggle("hidden", !collection);
    elements.libraryCollectionEmpty.classList.toggle("hidden", !collection || videos.length > 0);
    const previous = new Map(Array.from(elements.libraryList.children, (card) => [card.dataset.videoId, card]));
    const active = document.activeElement;
    const activeRow = active.closest(".library-card");
    let nextFocus = null;
    const statuses = { new: "В очереди", processing: "Обрабатывается", failed: "Не удалось обработать" };
    elements.libraryEmpty.classList.toggle("hidden", Boolean(collection) || videos.length > 0);
    elements.libraryTitleSearch.classList.toggle("hidden", !videos.length);
    const cards = videos.map((video) => {
      const old = previous.get(video.video_id);
      const fragment = elements.libraryCardTemplate.content.cloneNode(true);
      const card = fragment.firstElementChild;
      const find = (selector) => card.querySelector(selector);
      const actions = find(".library-actions");
      const meta = find(".library-meta");
      const watch = find(".watch-video-button");
      const retry = find(".retry-button");
      const processing = ["new", "processing"].includes(video.status);
      const ready = video.status === "indexed";
      const failed = video.status === "failed";
      const pathname = `/api/videos/${encodeURIComponent(video.video_id)}`;
      const topic = state.collections.find((item) => item.thematic && item.video_ids.includes(video.video_id));
      const titleKey = (text) => text.normalize("NFKC").toLowerCase()
        .replace(/\.(mp4|mkv|mov|webm|wav|mp3|m4a)$/i, "").replace(/\(\d{3,4}p\)$/, "")
        .replace(/[^\p{L}\p{N}]+/gu, "");
      const copiedTopic = topic && titleKey(topic.title) === titleKey(video.title);
      card.dataset.videoId = video.video_id;
      card.dataset.videoTitle = video.title;
      find(".library-title").textContent = video.title;
      find(".library-head").prepend(videoPreview(video));

      for (const value of [
        video.youtube_id ? "YouTube" : "",
        video.duration_seconds == null ? "" : formatDuration(video.duration_seconds),
        copiedTopic || topic?.collection_id === collection?.collection_id ? "" : topic?.title,
      ]) {
        if (!value) continue;
        const item = document.createElement("span");
        item.textContent = value;
        meta.append(item);
      }
      if (statuses[video.status]) {
        const status = document.createElement("span");
        status.className = `library-status ${video.status}`;
        status.textContent = statuses[video.status];
        meta.append(status);
      }
      showText(find(".library-error"), videoProblem(video));

      watch.classList.toggle("hidden", !canWatchVideo(video));
      watch.addEventListener("click", () => watchLibraryVideo(video.video_id));
      retry.classList.toggle("hidden", !failed);
      retry.addEventListener("click", () => retryVideo(video, video.profile || "draft"));
      const original = find(".original-button");
      original.classList.toggle("hidden", !failed || !video.youtube_id);
      original.addEventListener("click", () => uploadOriginal(video));

      const reindexForm = find(".reindex-form");
      const profile = find(".reindex-profile");
      reindexForm.classList.toggle("hidden", processing);
      if (failed) find(".reindex-button").textContent = "Повторить обработку";
      profile.value = old?.querySelector(".reindex-profile")?.value || video.profile || "draft";
      reindexForm.addEventListener("submit", (event) => {
        event.preventDefault();
        retryVideo(video, profile.value);
      });

      const topicButton = find(".topic-button");
      topicButton.classList.toggle("hidden", !ready || Boolean(topic && !copiedTopic));
      if (copiedTopic) topicButton.textContent = "Уточнить тему";
      topicButton.addEventListener("click", () => categorizeVideo(video, pathname));

      find(".delete-button").addEventListener("click", () => deleteVideo(video, pathname));

      for (const extension of ["json", "srt"]) {
        const link = find(`.download-${extension}`);
        link.href = `${pathname}/transcript/${extension}`;
        link.addEventListener("click", (event) => {
          event.preventDefault();
          downloadTranscript(link.href, `${video.title}.${extension}`);
        });
      }
      actions.open = old?.querySelector("details")?.open || false;
      updateVideoActions(card, state.videoActions.has(video.video_id));

      if (old && activeRow === old) {
        nextFocus = [...card.querySelectorAll("summary, button, select, a")]
          .find((control) => control.tagName === active.tagName && control.className === active.className);
      }
      return card;
    });
    elements.libraryList.replaceChildren(...cards);
    filterVideoList(elements.libraryList);
    renderLibraryWatch();
    nextFocus?.focus({ preventScroll: true });
  }

  return { bindEvents, renderLibrary, watchLibraryVideo, pausePlayback: () => pauseVideoPlayer(libraryPlayer) };
}

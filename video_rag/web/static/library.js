import { apiJson } from "./api.js";
import { createLibraryCatalog } from "./library-catalog.js";
import { createLibraryCollections } from "./library-collections.js";
import { createLibraryUpload } from "./library-upload.js";
import { createVideoActions } from "./library-video-actions.js";
import { getSelectedVideo, state } from "./state.js";
import { elements, notify } from "./ui.js";
import { filterVideoList } from "./video-list.js";

export function createLibraryController({
  selectTab, onVideoListUpdated, onLibraryUpdated, onVideoDeleted, onOpenVideoChat, onDiscussCollection,
}) {
  const videoActions = createVideoActions({ onVideoDeleted, revealVideoInLibrary, refreshAfterMutation });
  const catalog = createLibraryCatalog(getLibraryCollection, videoActions);
  const collections = createLibraryCollections({ selectLibraryCollection, refreshAfterMutation });
  const uploads = createLibraryUpload({ selectTab, revealVideoInLibrary, refreshAfterMutation });

  function getLibraryCollection() {
    return state.collections.find((collection) => collection.collection_id === state.libraryCollectionId);
  }

  function selectLibraryCollection(id) {
    state.libraryCollectionId = id;
    if (id === null) localStorage.removeItem("libraryCollectionId");
    else localStorage.setItem("libraryCollectionId", String(id));
    elements.libraryTitleSearch.value = "";
    catalog.renderLibrary();
  }

  async function openLibraryCollection(id) {
    if (!state.collections.some((collection) => collection.collection_id === id)) {
      await refreshVideos(true).catch(() => {});
    }
    if (!state.collections.some((collection) => collection.collection_id === id)) {
      notify("Подборка больше недоступна.", true);
      return;
    }
    state.libraryVideoId = null;
    selectLibraryCollection(id);
    selectTab("library", true);
    elements.libraryListTitle.focus({ preventScroll: true });
  }

  async function refreshVideos(afterMutation = false) {
    if (state.refreshInFlight) {
      if (!afterMutation) return state.refreshInFlight;
      await state.refreshInFlight.catch(() => {});
      return refreshVideos();
    }
    state.refreshInFlight = (async () => {
      const { videos, collections: savedCollections, busy } = await apiJson("/api/library/state");
      state.libraryBusy = busy;
      state.libraryNeedsRefresh = false;
      if (state.libraryLoaded && JSON.stringify([videos, savedCollections]) === JSON.stringify([state.videos, state.collections])) return;
      const previousVideo = getSelectedVideo();
      const firstLoad = !state.libraryLoaded;
      announceProcessing(videos);
      state.libraryLoaded = true;
      state.videos = videos;
      state.collections = savedCollections;
      onVideoListUpdated();
      collections.renderCollections();
      catalog.renderLibrary();
      onLibraryUpdated(previousVideo, firstLoad);
    })();
    try {
      await state.refreshInFlight;
    } finally {
      state.refreshInFlight = null;
      scheduleLibraryRefresh();
    }
  }

  function announceProcessing(videos) {
    const previous = new Map(state.videos.map((video) => [video.video_id, video]));
    for (const video of videos) {
      const before = previous.get(video.video_id) || state.acceptedVideos.get(video.video_id);
      state.acceptedVideos.delete(video.video_id);
      if (!before) continue;
      const newRevision = video.processing_revision !== before.processing_revision;
      if (video.status === "indexed" && (before.status !== "indexed" || newRevision)) {
        notify("Расшифровка готова", false, video.title, processedVideoAction(video.video_id));
      } else if (video.status === "failed" && before.status !== "failed") {
        notify("Не удалось обработать видео", true, video.title);
      }
      if (!state.summariesInProgress.has(video.video_id)) {
        if (video.summary_status === "ready" && (before.summary_status !== "ready" || newRevision)) {
          notify("Конспект готов", false, video.title, processedVideoAction(video.video_id));
        } else if (video.summary_status === "failed" && before.summary_status !== "failed") {
          notify("Не удалось создать конспект", true, video.title);
        }
      }
    }
  }

  async function refreshAfterMutation() {
    try {
      await refreshVideos(true);
    } catch {
      state.libraryNeedsRefresh = true;
      scheduleLibraryRefresh();
      notify("Изменения сохранены. Список обновится, когда библиотека снова станет доступна.", true);
    }
  }

  function scheduleLibraryRefresh() {
    window.clearTimeout(state.libraryRefreshTimer);
    state.libraryRefreshTimer = null;
    if (!document.hidden && (state.libraryBusy || state.libraryNeedsRefresh)) {
      state.libraryRefreshTimer = window.setTimeout(syncLibrary, 3000);
    }
  }

  function syncLibrary() {
    if (!document.hidden) refreshVideos().catch(() => {});
    else scheduleLibraryRefresh();
  }

  async function revealVideoInLibrary(id) {
    selectTab("library", true);
    await refreshVideos().catch(() => {});
    if (state.activeTab !== "library") return;
    const collection = getLibraryCollection();
    if (collection && !collection.video_ids.includes(id)) selectLibraryCollection(null);
    const card = Array.from(elements.libraryList.children).find((row) => row.dataset.videoId === id);
    if (!card) {
      notify("Этого видео больше нет в библиотеке.", true);
      return;
    }
    if (card.classList.contains("hidden")) {
      elements.libraryTitleSearch.value = "";
      filterVideoList(elements.libraryList);
    }
    card.tabIndex = -1;
    card.focus({ preventScroll: true });
    card.scrollIntoView({ block: "nearest" });
  }

  function processedVideoAction(id) {
    return {
      label: "Открыть видео",
      run: () => {
        if (!state.videos.some((video) => video.video_id === id && video.status === "indexed")) {
          return revealVideoInLibrary(id);
        }
        selectTab("library", true);
        const collection = getLibraryCollection();
        if (collection && !collection.video_ids.includes(id)) selectLibraryCollection(null);
        catalog.watchLibraryVideo(id);
      },
    };
  }

  function bindEvents() {
    catalog.bindEvents();
    collections.bindEvents();
    uploads.bindEvents();
    elements.libraryAllVideos.addEventListener("click", () => selectLibraryCollection(null));
    elements.libraryDiscussCollection.addEventListener("click", () => {
      const collection = getLibraryCollection();
      if (collection) onDiscussCollection(collection);
    });
    elements.libraryOpenVideoChat.addEventListener("click", () => {
      if (state.libraryVideoId) onOpenVideoChat(state.libraryVideoId);
    });
    document.addEventListener("visibilitychange", syncLibrary);
    window.addEventListener("focus", syncLibrary);
  }

  return {
    bindEvents,
    openLibraryCollection,
    pausePlayback: catalog.pausePlayback,
    processedVideoAction,
    refreshAfterMutation,
    refreshVideos,
  };
}

import { getSelectedVideo, state } from "./state.js";
import { elements } from "./ui.js";
import { canWatchVideo, filterVideoList } from "./video-list.js";

export function createVideoPicker(onVideoSelected) {
  function populateVideoSelect() {
    const active = elements.videoPickerList.contains(document.activeElement) ? document.activeElement.dataset.videoId : null;
    const scroll = elements.videoPickerList.scrollTop;
    const playable = state.videos.filter(canWatchVideo);
    if (!playable.some((video) => video.video_id === state.selectedVideoId)) {
      state.selectedVideoId = playable[0]?.video_id || "";
    }
    elements.videoPickerList.replaceChildren(...playable.map((video) => {
      const option = document.createElement("button");
      option.type = "button";
      option.dataset.videoId = video.video_id;
      option.dataset.videoTitle = video.title;
      option.textContent = video.title;
      option.addEventListener("click", () => {
        selectVideo(video.video_id);
        setVideoPickerOpen(false, true);
      });
      return option;
    }));
    filterVideoList(elements.videoPickerList);
    elements.videoSelect.disabled = !playable.length;
    if (!playable.length) setVideoPickerOpen(false);
    updateVideoSelect();
    elements.videoPickerList.scrollTop = scroll;
    if (active && playable.length) {
      const option = Array.from(elements.videoPickerList.children)
        .find((button) => button.dataset.videoId === active && !button.classList.contains("hidden"));
      (option || elements.videoPickerSearch).focus({ preventScroll: true });
    }
    localStorage.setItem("selectedVideoId", state.selectedVideoId);
  }

  function updateVideoSelect() {
    const video = getSelectedVideo();
    elements.selectedVideoTitle.textContent = video?.title || "Нет доступных видео";
    elements.videoSelect.title = video?.title || "";
    elements.videoSelect.setAttribute("aria-label", video ? `Выбрать видео. Сейчас: ${video.title}` : "Выбрать видео");
    for (const option of elements.videoPickerList.children) {
      option.setAttribute("aria-current", String(option.dataset.videoId === state.selectedVideoId));
    }
  }

  function setVideoPickerOpen(open, restoreFocus = false) {
    elements.videoPickerPanel.classList.toggle("hidden", !open);
    elements.videoSelect.setAttribute("aria-expanded", String(open));
    if (open) {
      elements.videoPickerSearch.value = "";
      filterVideoList(elements.videoPickerList);
      elements.videoPickerList.scrollTop = 0;
      elements.videoPickerSearch.focus();
    } else if (restoreFocus) {
      elements.videoSelect.focus();
    }
  }

  function closeVideoPickerOutside(event) {
    if (!elements.videoPickerPanel.classList.contains("hidden") && !elements.videoPicker.contains(event.target)) {
      setVideoPickerOpen(false);
    }
  }

  function selectVideo(id) {
    const changed = state.selectedVideoId !== id;
    state.selectedVideoId = id;
    updateVideoSelect();
    localStorage.setItem("selectedVideoId", id);
    onVideoSelected(changed);
  }

  function bindEvents() {
    elements.videoSelect.addEventListener("click", () => {
      setVideoPickerOpen(elements.videoPickerPanel.classList.contains("hidden"));
    });
    elements.videoPicker.addEventListener("keydown", (event) => {
      if (elements.videoPickerPanel.classList.contains("hidden")) return;
      if (event.key === "Escape") {
        event.preventDefault();
        setVideoPickerOpen(false, true);
      } else if (event.target === elements.videoPickerSearch && event.key === "ArrowDown") {
        event.preventDefault();
        elements.videoPickerList.querySelector("button:not(.hidden)")?.focus();
      }
    });
    document.addEventListener("click", closeVideoPickerOutside);
    document.addEventListener("focusin", closeVideoPickerOutside);
  }

  return { bindEvents, populateVideoSelect, selectVideo };
}

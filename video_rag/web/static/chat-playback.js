import { apiJson } from "./api.js";
import { formatDuration, pauseVideoPlayer, renderVideoPlayer, seekYouTube } from "./player.js";
import { state } from "./state.js";
import { elements, notify, showText, videoFilters } from "./ui.js";
import { filterVideoList } from "./video-list.js";

export function secondsForTimecode(timecode) {
  return timecode.split(":").reduce((seconds, value) => seconds * 60 + Number(value), 0);
}

export function frameImage(frame, videoId) {
  const image = document.createElement("img");
  image.src = `/api/videos/${encodeURIComponent(videoId)}/frames/${encodeURIComponent(frame.frame_id)}`;
  image.alt = frame.description || "Кадр из видео";
  image.loading = "lazy";
  return image;
}

export function createChatPlayback({ selectVideo, selectSingleMode, showChatTab }) {
  const chatPlayer = {
    file: elements.videoPlayer, youtube: elements.youtubePlayer, link: elements.youtubeLink,
    onError: playbackError, session: null,
  };

  function linkTimecodes(target, { videoId, sources = [], bare = false } = {}) {
    let linked = 0;
    const sourceIds = new Set(sources.map((source) => source.video_id));
    const walker = document.createTreeWalker(target, NodeFilter.SHOW_TEXT, {
      acceptNode: (node) => node.parentElement.closest("a, code, button")
        ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT,
    });
    const nodes = [];
    while (walker.nextNode()) nodes.push(walker.currentNode);
    const time = String.raw`(?:\d{2,}:)?\d{2}:\d{2}`;
    const bracketed = String.raw`\[(?<range>(?<start>${time})(?:\s*[-–—]\s*${time})?)\]`;
    const sourceLabel = String.raw`\[\[S(?<source>\d+)(?:\|(?<sourceRange>${time}(?:\s*[-–—]\s*${time})?))?\]\]`;
    const pattern = new RegExp(
      String.raw`(?:(?<adjacent>(?<![\d:])${time})\s+)?${sourceLabel}|${bracketed}`
      + (bare ? String.raw`|(?<![\d:])(?<plain>${time})(?![\d:])` : ""), "g",
    );
    nodes.forEach((node) => {
      const fragment = document.createDocumentFragment();
      let start = 0;
      for (const match of node.textContent.matchAll(pattern)) {
        const { source: number, sourceRange, adjacent, range, start: bracketStart, plain } = match.groups;
        const source = sources[Number(number) - 1];
        const timestamp = source ? formatDuration(source.seconds) : (bracketStart || plain);
        if (!timestamp) continue;
        const seconds = secondsForTimecode(timestamp);
        const matching = new Set(sources
          .filter((entry) => Math.floor(entry.seconds) === seconds)
          .map((entry) => entry.video_id));
        const candidates = matching.size ? matching : sourceIds;
        const available = [...candidates].filter((id) => {
          const video = state.videos.find((item) => item.video_id === id);
          return video && (video.duration_seconds == null || seconds <= video.duration_seconds);
        });
        const id = source?.video_id || videoId || (available.length === 1 ? available[0] : null);
        if (!id && available.length < 2) continue;
        fragment.append(node.textContent.slice(start, match.index));
        if (adjacent && secondsForTimecode(adjacent) !== seconds) fragment.append(`${adjacent} `);
        fragment.append(timecodeButton(timestamp, id, sourceRange || range || timestamp, available));
        linked++;
        start = match.index + match[0].length;
      }
      if (start) {
        fragment.append(node.textContent.slice(start));
        node.replaceWith(fragment);
      }
    });
    return linked;
  }

  async function jumpToCitation(citation, videoId = state.selectedVideoId, anchor = null) {
    const video = state.videos.find((item) => item.video_id === videoId);
    if (!video) {
      notify("Этого видео больше нет в библиотеке.", true);
      return;
    }
    const preview = state.activeTab === "chat" && state.dialogueMode === "library";
    if (preview) {
      if (!anchor?.isConnected) return;
      if (state.previewVideoId && elements.inlineMoment.parentElement !== anchor) renderVideoPlayer(null, chatPlayer);
      state.previewVideoId = videoId;
      elements.videoEmpty.classList.add("hidden");
      showText(elements.inlineMomentError, "");
      elements.inlineMomentTitle.textContent = video.title;
      if (elements.inlineMoment.parentElement !== anchor) anchor.append(elements.inlineMoment);
      if (elements.videoFrame.parentElement !== elements.inlineMomentPlayer) {
        elements.inlineMomentPlayer.append(elements.videoFrame);
        elements.inlineMomentLink.append(elements.youtubeLink);
      }
      elements.inlineMoment.classList.remove("hidden");
      renderVideoPlayer(video, chatPlayer);
      elements.inlineMoment.scrollIntoView({ block: "nearest" });
    } else {
      if (state.selectedVideoId !== videoId) selectVideo(videoId);
      if (state.dialogueMode !== "single") selectSingleMode();
      if (state.activeTab !== "chat") showChatTab();
      elements.videoFrame.focus();
    }
    const request = ++state.seekRequest;
    try {
      const data = await apiJson(`/api/videos/${encodeURIComponent(video.video_id)}/jump/${encodeURIComponent(citation)}`);
      if (request !== state.seekRequest || (preview
        ? state.previewVideoId !== videoId
        : state.dialogueMode !== "single" || state.selectedVideoId !== videoId)) return;
      if (video.youtube_id) {
        const session = chatPlayer.session;
        if (session?.id === video.youtube_id) seekYouTube(session, Number(data.seconds));
      } else {
        const player = elements.videoPlayer;
        const seek = () => {
          if (request !== state.seekRequest || (preview ? state.previewVideoId : state.selectedVideoId) !== videoId) return;
          player.currentTime = Number(data.seconds || 0);
          player.play().catch(() => {});
        };
        if (player.readyState >= HTMLMediaElement.HAVE_METADATA) seek();
        else player.addEventListener("loadedmetadata", seek, { once: true });
      }
    } catch {
      if (request === state.seekRequest) playbackError("Не удалось открыть этот момент видео.");
    }
  }

  function playbackError(message) {
    if (state.previewVideoId) showText(elements.inlineMomentError, message);
    else notify(message, true);
  }

  function closeInlineMoment() {
    if (!state.previewVideoId) return;
    state.seekRequest++;
    state.previewVideoId = null;
    elements.inlineMoment.classList.add("hidden");
    showText(elements.inlineMomentError, "");
    renderVideoPlayer(null, chatPlayer);
    elements.viewer.append(elements.videoFrame);
    elements.viewerToolbar.append(elements.youtubeLink);
    elements.tabChat.append(elements.inlineMoment);
  }

  function chooseMomentVideo(timecode, ids, anchor) {
    elements.momentTitle.textContent = `Где смотреть ${timecode}?`;
    elements.momentVideos.replaceChildren(...ids.map((id) => {
      const video = state.videos.find((item) => item.video_id === id);
      const button = document.createElement("button");
      button.type = "button";
      button.className = "secondary";
      button.textContent = video?.title || "Видео";
      button.dataset.videoTitle = button.textContent;
      button.addEventListener("click", () => {
        elements.momentDialog.close();
        jumpToCitation(timecode, id, anchor);
      });
      return button;
    }));
    videoFilters.get(elements.momentVideos).value = "";
    filterVideoList(elements.momentVideos);
    elements.momentChoices.classList.remove("hidden");
    elements.momentDialog.showModal();
  }

  function timecodeButton(timecode, videoId, label = timecode, candidates = []) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "timecode";
    button.textContent = label;
    const video = state.videos.find((item) => item.video_id === videoId);
    if (video && state.dialogueMode !== "single") button.title = video.title;
    if (videoId || !candidates.length) {
      button.setAttribute("aria-label", button.title
        ? `Смотреть «${video.title}» с ${label}` : `Смотреть с ${label}`);
      button.addEventListener("click", () => jumpToCitation(timecode, videoId, button.closest(".message")));
    } else {
      button.setAttribute("aria-label", `Выбрать видео для ${label}`);
      button.addEventListener("click", () => chooseMomentVideo(timecode, candidates, button.closest(".message")));
    }
    return button;
  }

  function sourceButton(source) {
    const timecode = formatDuration(source.seconds);
    const button = timecodeButton(timecode, source.video_id);
    button.classList.add("source-button");
    button.textContent = `${source.title} / ${timecode}`;
    button.setAttribute("aria-label", `Смотреть «${source.title}» с ${timecode}`);
    return button;
  }

  function bindEvents() {
    elements.closeInlineMoment.addEventListener("click", () => {
      const message = elements.inlineMoment.closest(".message");
      closeInlineMoment();
      message?.querySelector(".timecode")?.focus({ preventScroll: true });
    });
    elements.videoPlayer.addEventListener("error", () => {
      if (elements.videoPlayer.hasAttribute("src")) playbackError("Не удалось воспроизвести файл.");
    });
  }

  return {
    bindEvents,
    closeInlineMoment,
    linkTimecodes,
    sourceButton,
    timecodeButton,
    showVideo: (video) => renderVideoPlayer(video, chatPlayer),
    pause: () => pauseVideoPlayer(chatPlayer),
  };
}

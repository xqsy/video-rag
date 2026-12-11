const state = {
  videos: [],
  collections: [],
  selectedVideoId: localStorage.getItem("selectedVideoId") || "",
  dialogueMode: (localStorage.getItem("dialogueScope") || "single") === "single" ? "single" : "library",
  activeTab: localStorage.getItem("activeTab") === "library" ? "library" : "chat",
  libraryCollectionId: Number(localStorage.getItem("libraryCollectionId")) || null,
  libraryVideoId: null,
  legacyChats: loadJson("chatByVideo", {}),
  videoChatItems: new Map(),
  videoChatImports: new Map(),
  videoChatLoads: new Map(),
  videoChatChanges: new Set(),
  videoQuestionRetries: new Map(),
  renderedDialogue: null,
  activeLibraryChatId: Number(localStorage.getItem("activeLibraryChatId")) || null,
  libraryChats: [],
  libraryChatTurns: new Map(),
  libraryChatLoads: new Map(),
  pendingLibraryQuestions: new Map(),
  libraryQuestionRetries: new Map(),
  libraryChatDrafts: new Map(),
  libraryChatsRequest: null,
  libraryChatsError: "",
  creatingLibraryChat: false,
  libraryChatChanges: new Set(),
  deletedLibraryChats: new Set(),
  libraryLoaded: false,
  libraryBusy: false,
  libraryRefreshTimer: null,
  libraryNeedsRefresh: false,
  refreshInFlight: null,
  acceptedVideos: new Map(),
  youtubeApi: null,
  previewVideoId: null,
  seekRequest: 0,
  answerKey: null,
  chatError: null,
  summariesInProgress: new Set(),
  summaryRequest: 0,
  adding: false,
  videoActions: new Set(),
};

const elements = Object.fromEntries([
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

const tabs = document.querySelectorAll("[data-tab]");
const modeButtons = document.querySelectorAll("[data-dialogue-mode]");
const sourceButtons = document.querySelectorAll("[data-source]");
const chatSubmit = elements.chatForm.querySelector("button");
const videoFilters = new Map(Array.from(document.querySelectorAll("[data-video-filter]"), (input) => [
  document.getElementById(input.getAttribute("aria-controls")), input,
]));
const chatPlayer = {
  file: elements.videoPlayer, youtube: elements.youtubePlayer, link: elements.youtubeLink,
  onError: playbackError, session: null,
};
const libraryPlayer = {
  file: elements.libraryVideoPlayer, youtube: elements.libraryYoutubePlayer, link: elements.libraryYoutubeLink,
  onError: (message) => showText(elements.libraryWatchError, message), session: null,
};

function loadJson(key, fallback) {
  try {
    const value = localStorage.getItem(key);
    return value ? JSON.parse(value) : fallback;
  } catch {
    return fallback;
  }
}

function saveJson(key, value) {
  localStorage.setItem(key, JSON.stringify(value));
}

function showText(target, text) {
  target.textContent = text;
  target.classList.toggle("hidden", !text);
}

function notify(message, isError = false, details = "", action = null) {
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

function selectedValues(list) {
  return Array.from(list.querySelectorAll("input:checked"), (input) => input.value);
}

function normalizeVideoTitle(title) {
  return title.normalize("NFKC").toLowerCase().replaceAll("ё", "е");
}

function filterVideoList(list) {
  const search = videoFilters.get(list);
  const query = normalizeVideoTitle(search.value.trim());
  let matches = 0;
  for (const row of list.children) {
    const visible = normalizeVideoTitle(row.dataset.videoTitle).includes(query);
    row.classList.toggle("hidden", !visible);
    if (visible) matches++;
  }
  search.disabled = !list.children.length;
  const noResults = query && list.children.length && !matches ? "Видео с таким названием не найдено." : "";
  showText(document.getElementById(`${list.id}-no-results`), noResults);
}

function videoPreview(video) {
  const preview = elements.videoPreviewTemplate.content.firstElementChild.cloneNode(true);
  if (video.youtube_id || !/\.(wav|mp3|m4a)$/i.test(video.title)) {
    const image = preview.querySelector("img");
    image.addEventListener("load", () => image.classList.add("loaded"));
    image.src = `/api/videos/${encodeURIComponent(video.video_id)}/preview?v=${video.processing_revision ?? 0}`;
  }
  return preview;
}

function renderVideoChoices(list, videos, selected) {
  const active = list.contains(document.activeElement) ? document.activeElement.value : null;
  const scroll = list.scrollTop;
  const choices = videos.map((video) => {
    const label = document.createElement("label");
    label.className = "inline-choice";
    label.dataset.videoTitle = video.title;
    const input = document.createElement("input");
    input.type = "checkbox";
    input.value = video.video_id;
    input.checked = selected.includes(video.video_id);
    const title = document.createElement("span");
    title.textContent = video.title;
    label.append(input, title);
    return label;
  });
  list.replaceChildren(...choices);
  if (!videos.length) list.textContent = "Пока нет доступных видео.";
  filterVideoList(list);
  list.scrollTop = scroll;
  if (active) Array.from(list.querySelectorAll("input")).find((input) => input.value === active)?.focus({ preventScroll: true });
}

function formatDuration(seconds) {
  const total = Math.max(0, Math.floor(Number(seconds)));
  const parts = [Math.floor((total % 3600) / 60), total % 60];
  if (total >= 3600) parts.unshift(Math.floor(total / 3600));
  return parts.map((value) => String(value).padStart(2, "0")).join(":");
}

function getSelectedVideo() {
  return state.videos.find((video) => video.video_id === state.selectedVideoId) || null;
}

function getIndexedVideos() {
  return state.videos.filter((video) => video.status === "indexed");
}

function getDialogue() {
  const ready = getIndexedVideos().map((video) => video.video_id);
  if (state.dialogueMode === "library") {
    const chat = activeLibraryChat();
    return { key: chat ? `library:${chat.chat_id}` : "library", ids: ready, chat };
  }
  const id = state.selectedVideoId;
  return { key: id, ids: ready.includes(id) ? [id] : [] };
}

function setDialogueMode(mode) {
  if (state.dialogueMode !== mode) {
    rememberComposer();
    closeInlineMoment();
    state.dialogueMode = mode;
    localStorage.setItem("dialogueScope", mode);
    restoreComposer();
  }
  if (mode === "single") loadSelectedVideoChat();
  renderChat();
  if (mode === "single") renderSummary();
}

function getChatItems(key) {
  return state.videoChatItems.get(key) || [];
}

function videoChatUrl(videoId) {
  return `/api/videos/${encodeURIComponent(videoId)}/chat`;
}

function importVideoChat(videoId) {
  if (state.videoChatImports.has(videoId)) return state.videoChatImports.get(videoId);
  const items = state.legacyChats[videoId];
  if (!Array.isArray(items)) return;
  const turns = chatTurnsFromItems(items, videoId);
  if (!turns.length) return;
  const request = Promise.resolve()
    .then(() => chatRequest(`${videoChatUrl(videoId)}/import`, "POST", { turns }))
    .then(() => {
      delete state.legacyChats[videoId];
      persistLegacyChats();
    })
    .finally(() => state.videoChatImports.delete(videoId));
  state.videoChatImports.set(videoId, request);
  return request;
}

async function importVideoChats() {
  const results = await Promise.allSettled(
    state.videos.filter(({ video_id }) => Array.isArray(state.legacyChats[video_id]))
      .map(({ video_id }) => importVideoChat(video_id)),
  );
  if (results.some(({ status }) => status === "rejected")) {
    notify("Не удалось перенести часть переписки. Открой соответствующий чат, чтобы повторить.", true);
  }
}

async function loadSelectedVideoChat() {
  if (state.dialogueMode !== "single") return;
  const videoId = getSelectedVideo()?.video_id;
  if (!videoId || state.videoChatItems.has(videoId) || state.videoChatLoads.has(videoId)) return;
  if (state.chatError?.key === videoId) state.chatError = null;
  const request = Promise.resolve(importVideoChat(videoId))
    .then(() => chatRequest(videoChatUrl(videoId), "GET"));
  state.videoChatLoads.set(videoId, request);
  try {
    const turns = await request;
    if (state.videoChatLoads.get(videoId) === request) {
      state.videoChatItems.set(videoId, chatItemsFromTurns(turns));
    }
  } catch (error) {
    if (state.videoChatLoads.get(videoId) === request) {
      state.chatError = { key: videoId, message: actionError(error, "Не удалось загрузить переписку.") };
    }
  } finally {
    if (state.videoChatLoads.get(videoId) === request) {
      state.videoChatLoads.delete(videoId);
      if (state.dialogueMode === "single" && state.selectedVideoId === videoId) renderChat();
    }
  }
}

function escapeHtml(text) {
  return String(text)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function applyInlineMarkdown(text) {
  let value = escapeHtml(text);
  value = value.replace(/`([^`]+)`/g, "<code>$1</code>");
  value = value.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  value = value.replace(/\*([^*]+)\*/g, "<em>$1</em>");
  value = value.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noreferrer noopener">$1</a>');
  return value;
}

function markdownToHtml(markdown) {
  const source = String(markdown || "").replace(/\r\n/g, "\n");
  const lines = source.split("\n");
  const html = [];
  let inList = false;
  let inCode = false;
  let codeLines = [];
  let paragraph = [];

  function flushParagraph() {
    if (!paragraph.length) {
      return;
    }
    html.push(`<p>${paragraph.map((line) => applyInlineMarkdown(line)).join("<br>")}</p>`);
    paragraph = [];
  }

  function closeList() {
    if (!inList) {
      return;
    }
    html.push("</ul>");
    inList = false;
  }

  lines.forEach((rawLine) => {
    const line = rawLine.replace(/\t/g, "    ");
    const trimmed = line.trim();

    if (trimmed.startsWith("```")) {
      closeList();
      flushParagraph();
      if (inCode) {
        html.push(`<pre><code>${escapeHtml(codeLines.join("\n"))}</code></pre>`);
        codeLines = [];
        inCode = false;
      } else {
        inCode = true;
      }
      return;
    }

    if (inCode) {
      codeLines.push(rawLine);
      return;
    }

    if (!trimmed) {
      closeList();
      flushParagraph();
      return;
    }

    if (/^---+$/.test(trimmed) || /^\*\*\*+$/.test(trimmed)) {
      closeList();
      flushParagraph();
      html.push("<hr>");
      return;
    }

    const headingMatch = trimmed.match(/^(#{1,4})\s+(.*)$/);
    if (headingMatch) {
      closeList();
      flushParagraph();
      const level = headingMatch[1].length;
      html.push(`<h${level}>${applyInlineMarkdown(headingMatch[2])}</h${level}>`);
      return;
    }

    const quoteMatch = trimmed.match(/^>\s?(.*)$/);
    if (quoteMatch) {
      closeList();
      flushParagraph();
      html.push(`<blockquote>${applyInlineMarkdown(quoteMatch[1])}</blockquote>`);
      return;
    }

    const listMatch = trimmed.match(/^[-*]\s+(.*)$/);
    if (listMatch) {
      flushParagraph();
      if (!inList) {
        html.push("<ul>");
        inList = true;
      }
      html.push(`<li>${applyInlineMarkdown(listMatch[1])}</li>`);
      return;
    }

    closeList();
    paragraph.push(trimmed);
  });

  closeList();
  flushParagraph();
  if (inCode) {
    html.push(`<pre><code>${escapeHtml(codeLines.join("\n"))}</code></pre>`);
  }

  return html.join("");
}

function renderMarkdown(target, markdown) {
  target.classList.add("markdown");
  target.innerHTML = markdownToHtml(markdown);
}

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

function renderPlain(target, text) {
  target.classList.remove("markdown");
  target.textContent = text;
}

function secondsForTimecode(timecode) {
  return timecode.split(":").reduce((seconds, value) => seconds * 60 + Number(value), 0);
}

function frameImage(frame, videoId) {
  const image = document.createElement("img");
  image.src = `/api/videos/${encodeURIComponent(videoId)}/frames/${encodeURIComponent(frame.frame_id)}`;
  image.alt = frame.description || "Кадр из видео";
  image.loading = "lazy";
  return image;
}

function renderSummaryContent(data, videoId) {
  const target = elements.summaryContent;
  target.className = "summary-content";
  renderMarkdown(target, data.summary || "Конспект пуст.");
  linkTimecodes(target, { videoId });
  const moments = Array.from(target.querySelectorAll(".timecode"));
  for (const frame of data.frames || []) {
    const figure = document.createElement("figure");
    const caption = document.createElement("figcaption");
    const timecode = timecodeButton(formatDuration(frame.seconds), videoId);
    caption.append(timecode, ` ${frame.description || frame.excerpt || ""}`);
    figure.className = "key-frame";
    figure.append(frameImage(frame, videoId), caption);
    const anchor = moments.find((moment) => {
      const times = moment.textContent.match(/(?:\d{2,}:)?\d{2}:\d{2}/g).map(secondsForTimecode);
      return frame.seconds >= times[0] && frame.seconds <= (times[1] ?? times[0] + 1);
    }) || moments.find((moment) => {
      const start = secondsForTimecode(moment.textContent.match(/(?:\d{2,}:)?\d{2}:\d{2}/)[0]);
      return start >= frame.chunk_start && start <= frame.chunk_end;
    });
    const item = anchor?.closest("li, p");
    if (item?.matches("p")) item.after(figure);
    else (item || target).append(figure);
  }
}

function persistLegacyChats() {
  saveJson("chatByVideo", state.legacyChats);
}

function selectTab(tab, moveFocus = false) {
  const changed = state.activeTab !== tab;
  if (tab !== "chat") closeInlineMoment();
  if (changed) {
    if (state.activeTab === "chat") {
      state.seekRequest++;
      pauseVideoPlayer(chatPlayer);
    } else {
      pauseVideoPlayer(libraryPlayer);
    }
  }
  state.activeTab = tab;
  localStorage.setItem("activeTab", tab);
  elements.tabChat.classList.toggle("hidden", tab !== "chat");
  elements.tabLibrary.classList.toggle("hidden", tab !== "library");
  tabs.forEach((button) => {
    const active = button.dataset.tab === tab;
    button.classList.toggle("active", active);
    if (active) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  });
  if (changed && tab === "chat") {
    loadSelectedVideoChat();
    renderChat();
  }
  if (moveFocus) {
    const heading = tab === "chat" ? elements.workspaceTitle : elements.libraryTitle;
    heading.focus({ preventScroll: true });
    window.scrollTo(0, 0);
  }
}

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
  loadSelectedVideoChat();
  renderChat();
  if (changed) renderSummary();
}

function loadYouTubeApi() {
  if (!state.youtubeApi) {
    state.youtubeApi = new Promise((resolve, reject) => {
      window.onYouTubeIframeAPIReady = () => resolve(window.YT);
      const script = document.createElement("script");
      script.src = "https://www.youtube.com/iframe_api";
      script.onerror = () => {
        script.remove();
        state.youtubeApi = null;
        reject(new Error("Не удалось загрузить плеер YouTube."));
      };
      document.head.appendChild(script);
    });
  }
  return state.youtubeApi;
}

function renderVideoPlayer(video, player = chatPlayer) {
  const id = video?.youtube_id;
  const { file, youtube, link } = player;
  youtube.classList.toggle("hidden", !id);
  link.classList.toggle("hidden", !id);
  file.classList.toggle("hidden", !video || Boolean(id));
  const src = video && !id ? `/api/videos/${encodeURIComponent(video.video_id)}/file` : "";
  if (src !== (file.getAttribute("src") || "")) {
    if (src) {
      file.src = src;
    } else {
      file.removeAttribute("src");
    }
    file.load();
  }
  if (player.session?.id === id) return;
  player.session?.player?.destroy();
  player.session = null;
  youtube.replaceChildren();
  if (!id) return;

  const session = { id, player: null, ready: false, pendingSeconds: null, autoplay: false };
  player.session = session;
  link.href = `https://www.youtube.com/watch?v=${encodeURIComponent(id)}`;
  loadYouTubeApi().then((api) => {
    if (player.session !== session) return;
    const mount = document.createElement("div");
    youtube.append(mount);
    session.player = new api.Player(mount, {
      videoId: id,
      playerVars: { origin: window.location.origin, playsinline: 1 },
      events: {
        onReady: () => {
          if (player.session !== session) return;
          session.ready = true;
          if (session.pendingSeconds !== null) seekYouTube(session, session.pendingSeconds);
          else if (session.autoplay) session.player.playVideo();
        },
        onError: () => {
          if (player.session === session) player.onError("Видео не воспроизводится здесь. Откройте его на YouTube.");
        },
      },
    });
  }).catch(() => {
    if (player.session === session) player.onError("Не удалось загрузить плеер. Откройте видео на YouTube.");
  });
}

function pauseVideoPlayer(player) {
  player.file.pause();
  if (player.session) {
    player.session.autoplay = false;
    player.session.pendingSeconds = null;
    if (player.session.ready) player.session.player.pauseVideo();
  }
}

function seekYouTube(session, seconds) {
  if (session.ready) {
    session.player.seekTo(seconds, true);
    session.player.playVideo();
  } else {
    session.pendingSeconds = seconds;
  }
}

function renderChat() {
  const single = state.dialogueMode === "single";
  const video = single ? getSelectedVideo() : null;
  const dialogue = getDialogue();
  const chatId = dialogue.chat?.chat_id;
  const chatItems = single ? getChatItems(dialogue.key) : libraryChatItems(chatId);
  const answering = single ? state.answerKey === dialogue.key : state.pendingLibraryQuestions.has(chatId);
  const ready = single ? (
    dialogue.ids.length > 0 && state.videoChatItems.has(dialogue.key)
    && !state.videoChatChanges.has(dialogue.key)
  )
    : state.libraryChatTurns.has(chatId) && !state.libraryChatChanges.has(chatId);
  const hasMessages = chatItems.length > 0;
  elements.workspaceGrid.classList.toggle("group-mode", !single);
  elements.viewer.classList.toggle("hidden", !single);
  elements.summaryPanel.classList.toggle("hidden", !single);
  elements.groupPanel.classList.toggle("hidden", single);
  modeButtons.forEach((button) => {
    button.setAttribute("aria-pressed", String((button.dataset.dialogueMode === "single") === single));
  });
  elements.chatTitle.textContent = single ? "Чат по видео" : (dialogue.chat?.title || "Чат с библиотекой");
  elements.libraryChatMenu.classList.toggle("hidden", single || !chatId);
  if (single || !chatId) elements.libraryChatMenu.open = false;
  elements.renameLibraryChat.disabled = state.libraryChatChanges.has(chatId);
  elements.deleteLibraryChat.disabled = state.libraryChatChanges.has(chatId);
  if (state.activeTab === "chat" && !state.previewVideoId) renderVideoPlayer(video);
  if (single) renderVideoEmpty(video);
  elements.chatEmpty.classList.toggle("hidden", hasMessages);
  elements.chatMessages.classList.toggle("hidden", !hasMessages);
  elements.clearChat.classList.toggle("hidden", !single || !hasMessages);
  elements.clearChat.disabled = answering || state.videoChatChanges.has(dialogue.key);
  elements.questionInput.disabled = !ready;
  elements.questionInput.maxLength = single ? 4000 : 8000;
  elements.questionInput.placeholder = single ? "Спросите о содержании видео" : "Спроси о видео, конспекте или подборке";
  chatSubmit.disabled = !ready || (single ? state.answerKey !== null : answering);
  showText(elements.chatActivity, answering ? "Готовлю ответ…" : "");
  showText(elements.chatError, state.chatError?.key === dialogue.key ? state.chatError.message : "");

  if (!hasMessages) {
    closeInlineMoment();
    elements.chatMessages.replaceChildren();
    state.renderedDialogue = null;
    renderChatEmpty(video, dialogue);
    return;
  }

  const previous = state.renderedDialogue;
  const messages = elements.chatMessages;
  const signatures = chatItems.map((item) => JSON.stringify(item));
  const sameChat = previous?.key === dialogue.key;
  const follow = !sameChat || messages.scrollHeight - messages.clientHeight - messages.scrollTop < 50;
  let unchanged = 0;
  if (sameChat) {
    while (unchanged < signatures.length && signatures[unchanged] === previous.signatures[unchanged]) unchanged++;
  }
  while (messages.children.length > unchanged) {
    if (messages.lastElementChild.contains(elements.inlineMoment)) closeInlineMoment();
    messages.lastElementChild.remove();
  }
  chatItems.slice(unchanged).forEach((item) => {
    const fragment = elements.chatMessageTemplate.content.cloneNode(true);
    const root = fragment.querySelector(".message");
    const role = fragment.querySelector(".message-role");
    const content = fragment.querySelector(".message-content");
    root.classList.add(item.role);
    role.textContent = item.role === "user" ? "Вы" : "Ответ";
    if (item.role === "assistant") {
      const text = item.citedText || item.content;
      const body = text.replace(/\r?\n\r?\nТаймкоды: (?:\[(?:\d{2,}:)?\d{2}:\d{2}\][ \t]*)+$/, "");
      const sources = item.sources || [];
      const citations = body === text ? (item.citations || []) : [];
      const timecodeOptions = { videoId: video?.video_id || item.videoId, sources, bare: true };
      renderMarkdown(content, body);
      const linked = linkTimecodes(content, timecodeOptions);
      if (!linked && !item.citedText && (sources.length || citations.length)) {
        const moments = document.createElement("p");
        moments.append("Моменты в видео ");
        const buttons = sources.length ? sources.map(sourceButton)
          : citations.map((citation) => timecodeButton(citation, timecodeOptions.videoId));
        buttons.forEach((button) => moments.append(button, " "));
        content.append(moments);
      }
      if (item.collection) content.append(renderCreatedCollection(item.collection));
      for (const frame of item.frames || []) {
        const figure = document.createElement("figure");
        figure.className = "key-frame";
        const link = document.createElement("a");
        const image = frameImage(frame, frame.video_id);
        link.href = image.getAttribute("src");
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        link.append(image);
        const caption = document.createElement("figcaption");
        caption.append(timecodeButton(formatDuration(frame.seconds), frame.video_id));
        figure.append(link, caption);
        content.append(figure);
      }
    } else {
      renderPlain(content, item.content);
    }
    messages.append(fragment);
  });
  state.renderedDialogue = { key: dialogue.key, signatures };
  if (follow) messages.scrollTop = messages.scrollHeight;
}

function renderVideoEmpty(video) {
  elements.videoEmpty.classList.toggle("hidden", Boolean(video));
  if (video) return;
  const hasVideos = state.videos.length > 0;
  elements.videoEmptyTitle.textContent = hasVideos ? "Пока нет видео для просмотра" : "Добавьте первое видео";
  elements.videoEmptyText.textContent = hasVideos
    ? "Проверить, готовы ли записи, можно в библиотеке."
    : "Загрузите файл или вставьте ссылку на YouTube.";
  elements.videoEmpty.querySelector("[data-add-video]").classList.toggle("hidden", hasVideos);
  elements.videoEmpty.querySelector("[data-open-page]").classList.toggle("hidden", !hasVideos);
}

function renderChatEmpty(video, dialogue) {
  const single = state.dialogueMode === "single";
  const chatId = dialogue.chat?.chat_id;
  const canAsk = single ? (
    dialogue.ids.length > 0 && state.videoChatItems.has(dialogue.key)
    && !state.videoChatChanges.has(dialogue.key)
  ) : state.libraryChatTurns.has(chatId);
  elements.chatEmptyTitle.textContent = canAsk ? "О чём хотите узнать?" : (
    single ? "Задайте вопрос о видео" : "Чат с библиотекой"
  );
  if (canAsk) {
    elements.chatEmptyText.textContent = "Начните со своего вопроса или выберите один из примеров.";
  } else if (!single) {
    elements.chatEmptyText.textContent = state.libraryChatLoads.has(chatId) ? "Загружаю переписку…"
      : !chatId ? "Создай чат, чтобы искать по видео и собирать подборки."
      : "Открой чат ещё раз, чтобы загрузить переписку.";
  } else if (state.videoChatLoads.has(dialogue.key)) {
    elements.chatEmptyText.textContent = "Загружаю переписку…";
  } else if (dialogue.ids.length && !state.videoChatItems.has(dialogue.key)) {
    elements.chatEmptyText.textContent = "Открой чат ещё раз, чтобы загрузить переписку.";
  } else if (video?.status === "failed") {
    elements.chatEmptyText.textContent = "Повторите обработку видео в библиотеке, чтобы задать вопрос.";
  } else {
    elements.chatEmptyText.textContent = "Когда видео будет готово, здесь можно будет обсудить его содержание.";
  }

  elements.questionSuggestions.classList.toggle("hidden", !canAsk);
  const mode = state.dialogueMode;
  if (!canAsk || elements.questionSuggestions.dataset.mode === mode) return;
  elements.questionSuggestions.dataset.mode = mode;
  const examples = !single
    ? ["Какие подборки есть?", "В каком видео объясняют эту тему?", "Собери подборку по теме"]
    : ["О чём это видео?", "Какие моменты самые важные?"];
  elements.questionSuggestions.replaceChildren(...examples.map((question) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "secondary";
    button.textContent = question;
    button.addEventListener("click", () => {
      elements.questionInput.value = question;
      elements.questionInput.focus();
    });
    return button;
  }));
}

function showSummaryText(text) {
  elements.summaryContent.className = "summary-content empty";
  renderPlain(elements.summaryContent, text);
}

async function renderSummary(feedback = "") {
  const request = ++state.summaryRequest;
  if (state.dialogueMode !== "single") return;
  const video = getSelectedVideo();
  const ready = video?.status === "indexed";
  const generating = state.summariesInProgress.has(video?.video_id) || video?.summary_status === "pending";
  elements.generateSummary.disabled = !ready || generating;
  elements.generateSummary.textContent = generating ? "Создаю конспект…" : "Создать конспект";
  elements.summaryFeedback.classList.toggle("error", Boolean(feedback));
  showText(elements.summaryFeedback, feedback);
  if (!ready) {
    showSummaryText(video?.status === "failed"
      ? "Повторите обработку видео в библиотеке."
      : (video ? "Создайте конспект, когда видео будет готово." : "Выберите видео, чтобы создать конспект."));
    return;
  }
  if (generating) {
    showSummaryText("Собираю основные моменты видео…");
    return;
  }
  showSummaryText("Загружаю конспект…");
  try {
    const data = await apiJson(`/api/videos/${encodeURIComponent(video.video_id)}/summary`);
    if (request !== state.summaryRequest) return;
    if (data.summary) {
      renderSummaryContent(data, video.video_id);
      elements.generateSummary.textContent = "Обновить конспект";
    } else if (video.summary_status === "failed") {
      showSummaryText("Автоматически создать конспект не удалось. Попробуйте создать его вручную.");
    } else {
      showSummaryText("Создайте конспект, чтобы сохранить основные моменты видео.");
    }
  } catch {
    if (request === state.summaryRequest) showSummaryText("Не удалось загрузить конспект. Попробуйте обновить страницу.");
  }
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

function canWatchVideo(video) {
  return Boolean(video && (video.status === "indexed" || video.youtube_id));
}

function getLibraryCollection() {
  return state.collections.find((collection) => collection.collection_id === state.libraryCollectionId);
}

function selectLibraryCollection(id) {
  state.libraryCollectionId = id;
  if (id === null) localStorage.removeItem("libraryCollectionId");
  else localStorage.setItem("libraryCollectionId", String(id));
  elements.libraryTitleSearch.value = "";
  renderLibrary();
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

function renderLibrary() {
  const collection = getLibraryCollection();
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
    topicButton.addEventListener("click", () => runVideoAction(video, async () => {
      const collection = await apiJson(`${pathname}/topic`, { method: "POST" });
      return `Видео добавлено в подборку «${collection.title}».`;
    }, "Не удалось подобрать тему. Попробуйте ещё раз."));

    const deleteButton = find(".delete-button");
    deleteButton.addEventListener("click", () => {
      if (!window.confirm(`Удалить «${video.title}» из библиотеки?`)) return;
      runVideoAction(video, async () => {
        await apiJson(pathname, { method: "DELETE" });
        state.videoChatItems.delete(video.video_id);
        state.videoChatLoads.delete(video.video_id);
        state.videoQuestionRetries.delete(video.video_id);
        delete state.legacyChats[video.video_id];
        persistLegacyChats();
        return "Видео удалено.";
      }, "Не удалось удалить видео. Попробуйте ещё раз.");
    });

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

function renderCollections() {
  const focusedId = document.activeElement?.dataset.collectionId;
  const { scrollTop, scrollLeft } = elements.collectionList;
  elements.collectionList.replaceChildren(...state.collections.map((collection) => {
    const item = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";
    button.className = "text-button";
    button.dataset.collectionId = collection.collection_id;
    button.textContent = collection.title;
    button.addEventListener("click", () => selectLibraryCollection(collection.collection_id));
    item.append(button);
    return item;
  }));
  elements.collectionList.scrollTop = scrollTop;
  elements.collectionList.scrollLeft = scrollLeft;
  if (focusedId) {
    elements.collectionList.querySelector(`[data-collection-id="${focusedId}"]`)?.focus({ preventScroll: true });
  }
  elements.collectionsEmpty.classList.toggle("hidden", state.collections.length > 0);
  renderCollectionEditor();
}

async function discussLibraryCollection() {
  const collection = getLibraryCollection();
  if (!collection) return;
  setDialogueMode("library");
  selectTab("chat", true);
  await loadLibraryChats();
  const existing = state.libraryChats.find((chat) => chat.scope.collection_id === collection.collection_id);
  if (existing) await openLibraryChat(existing.chat_id);
  else if (!state.libraryChatsError) await createLibraryChat({ collection_id: collection.collection_id }, collection.title);
}

function renderCollectionEditor(loadCollection = false) {
  const id = elements.collectionEditor.value;
  const collection = state.collections.find((item) => String(item.collection_id) === id);
  const selected = loadCollection ? (collection?.video_ids || []) : selectedValues(elements.collectionVideos);
  elements.collectionEditor.replaceChildren(new Option("Новая подборка", ""),
    ...state.collections.map((item) => new Option(item.title, item.collection_id)));
  elements.collectionEditor.value = collection ? id : "";
  if (loadCollection) elements.collectionTitle.value = collection?.title || "";
  renderVideoChoices(elements.collectionVideos, state.videos, selected);
}

async function submitCollection(event) {
  event.preventDefault();
  const submit = elements.collectionForm.querySelector("button");
  const id = elements.collectionEditor.value;
  const title = elements.collectionTitle.value.trim();
  if (!title) {
    showText(elements.collectionError, "Укажите название подборки.");
    return;
  }
  submit.disabled = true;
  showText(elements.collectionError, "");
  try {
    const collection = await apiJson(id ? `/api/collections/${id}` : "/api/collections", {
      method: id ? "PUT" : "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title, video_ids: selectedValues(elements.collectionVideos) }),
    });
    await refreshAfterMutation();
    if (elements.collectionEditor.value === id) {
      elements.collectionEditor.value = String(collection.collection_id);
      if (elements.collectionEditor.selectedIndex >= 0) renderCollectionEditor(true);
    }
    notify("Подборка сохранена.");
  } catch (error) {
    showText(elements.collectionError, actionError(error, "Не удалось сохранить подборку. Попробуйте ещё раз."));
  } finally {
    submit.disabled = false;
  }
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
    if (state.previewVideoId && elements.inlineMoment.parentElement !== anchor) renderVideoPlayer(null);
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
    renderVideoPlayer(video);
    elements.inlineMoment.scrollIntoView({ block: "nearest" });
  } else {
    if (state.selectedVideoId !== videoId) selectVideo(videoId);
    if (state.dialogueMode !== "single") setDialogueMode("single");
    if (state.activeTab !== "chat") selectTab("chat");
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
  renderVideoPlayer(null);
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

async function apiJson(url, options = {}) {
  const response = await fetch(url, options);
  const contentType = response.headers.get("content-type") || "";
  const data = contentType.includes("application/json") ? await response.json() : null;
  if (!response.ok) {
    const error = new Error(typeof data?.detail === "string" ? data.detail : "");
    error.status = response.status;
    throw error;
  }
  return data;
}

function actionError(error, fallback) {
  const guidance = {
    "Файл пустой.": "Файл пустой. Выберите другой файл.",
    "Видео не найдено.": "Этого видео больше нет в библиотеке.",
    "Введите ссылку на отдельный ролик YouTube.": "Вставьте ссылку на отдельное видео YouTube.",
    "Введите код языка, например pl, или оставьте поле пустым.": "Проверьте код языка или оставьте поле пустым.",
    "Видео уже в очереди или обрабатывается.": "Видео уже обрабатывается. Подождите немного.",
    "Дождитесь окончания обработки видео.": "Дождитесь окончания обработки видео.",
    "В области диалога пока нет готовых видео.": "Выберите готовое видео и задайте вопрос снова.",
    "Некоторые видео отсутствуют в библиотеке.": "Некоторые видео удалены. Проверьте состав подборки.",
  };
  return error.status >= 400 && error.status < 500 && Object.hasOwn(guidance, error.message)
    ? guidance[error.message] : fallback;
}

async function refreshVideos(afterMutation = false) {
  if (state.refreshInFlight) {
    if (!afterMutation) return state.refreshInFlight;
    await state.refreshInFlight.catch(() => {});
    return refreshVideos();
  }
  state.refreshInFlight = (async () => {
    const { videos, collections, busy } = await apiJson("/api/library/state");
    state.libraryBusy = busy;
    state.libraryNeedsRefresh = false;
    if (state.libraryLoaded && JSON.stringify([videos, collections]) === JSON.stringify([state.videos, state.collections])) return;
    const previousVideo = getSelectedVideo();
    const firstLoad = !state.libraryLoaded;
    announceProcessing(videos);
    state.libraryLoaded = true;
    state.videos = videos;
    state.collections = collections;
    populateVideoSelect();
    renderCollections();
    renderLibrary();
    loadSelectedVideoChat();
    renderChat();
    if (firstLoad || JSON.stringify(previousVideo) !== JSON.stringify(getSelectedVideo())) renderSummary();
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
      watchLibraryVideo(id);
    },
  };
}

async function submitQuestion(event) {
  event.preventDefault();
  if (state.dialogueMode === "library") return submitLibraryQuestion();
  const { key, ids } = getDialogue();
  const question = elements.questionInput.value.trim();
  const chatItems = state.videoChatItems.get(key);
  if (state.answerKey !== null || !ids.length || !question || !chatItems
    || state.videoChatChanges.has(key)) return;

  const previous = state.videoQuestionRetries.get(key);
  const requestId = previous?.question === question ? previous.requestId : newLibraryRequestId();
  state.videoQuestionRetries.set(key, { question, requestId });
  state.answerKey = key;
  state.chatError = null;
  chatItems.push({ role: "user", content: question });
  elements.questionInput.value = "";
  renderChat();

  try {
    const turn = await chatRequest(`${videoChatUrl(key)}/turns`, "POST", {
      question, request_id: requestId,
    });
    chatItems.splice(-1, 1, ...chatItemsFromTurns([turn]));
    state.videoQuestionRetries.delete(key);
  } catch (error) {
    chatItems.pop();
    if (error.status === 409) {
      state.videoChatItems.delete(key);
      state.videoQuestionRetries.delete(key);
      loadSelectedVideoChat();
    }
    state.chatError = { key, message: actionError(error, "Не удалось получить ответ. Попробуйте ещё раз.") };
    if (getDialogue().key === key && !elements.questionInput.value) elements.questionInput.value = question;
  } finally {
    state.answerKey = null;
    renderChat();
  }
}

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

function uploadOriginal(video) {
  const input = document.createElement("input");
  input.type = "file";
  input.accept = "audio/*,video/*,.mkv";
  input.addEventListener("change", () => {
    if (!input.files.length) return;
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

async function generateSummary() {
  const video = getSelectedVideo();
  if (video?.status !== "indexed" || video.summary_status === "pending" || state.summariesInProgress.has(video.video_id)) return;
  const id = video.video_id;
  state.summariesInProgress.add(id);
  state.summaryRequest++;
  elements.generateSummary.disabled = true;
  elements.generateSummary.textContent = "Создаю конспект…";
  elements.summaryFeedback.classList.remove("error");
  showText(elements.summaryFeedback, "Собираю основные моменты видео…");
  try {
    const data = await apiJson(`/api/videos/${encodeURIComponent(id)}/summary`, { method: "POST" });
    notify(video.summary_status === "ready" ? "Конспект обновлён" : "Конспект готов",
      false, video.title, processedVideoAction(id));
    await refreshAfterMutation();
    if (getSelectedVideo()?.video_id === id) {
      renderSummaryContent(data, id);
      elements.generateSummary.textContent = "Обновить конспект";
      showText(elements.summaryFeedback, "");
    }
  } catch {
    state.summariesInProgress.delete(id);
    if (getSelectedVideo()?.video_id === id) {
      renderSummary("Не удалось создать конспект. Попробуйте ещё раз.");
    }
  } finally {
    state.summariesInProgress.delete(id);
    if (getSelectedVideo()?.video_id === id) {
      const current = getSelectedVideo();
      elements.generateSummary.disabled = current.status !== "indexed" || current.summary_status === "pending";
    }
  }
}

async function clearChat() {
  const { key } = getDialogue();
  if (state.dialogueMode !== "single" || !state.videoChatItems.has(key)
    || state.answerKey === key || state.videoChatChanges.has(key)
    || !window.confirm("Очистить сообщения в этом чате?")) return;
  state.videoChatChanges.add(key);
  if (state.chatError?.key === key) state.chatError = null;
  renderChat();
  try {
    await chatRequest(videoChatUrl(key), "DELETE");
    if (state.videoChatItems.has(key)) state.videoChatItems.set(key, []);
    state.videoQuestionRetries.delete(key);
  } catch (error) {
    state.chatError = { key, message: actionError(error, "Не удалось очистить переписку.") };
  } finally {
    state.videoChatChanges.delete(key);
    if (getDialogue().key === key) {
      renderChat();
      if (!elements.questionInput.disabled) elements.questionInput.focus();
    }
  }
}

function fitChatPanel() {
  if (state.activeTab !== "chat") return;
  const top = elements.chatPanel.getBoundingClientRect().top + window.scrollY;
  const height = document.documentElement.clientHeight - top - 12;
  elements.chatPanel.style.setProperty("--chat-height", `${Math.floor(height)}px`);
}

async function init() {
  tabs.forEach((button) => button.addEventListener("click", () => selectTab(button.dataset.tab, true)));
  modeButtons.forEach((button) => button.addEventListener("click", () => {
    setDialogueMode(button.dataset.dialogueMode);
    if (state.dialogueMode === "library") loadLibraryChats();
  }));
  elements.closeInlineMoment.addEventListener("click", () => {
    const message = elements.inlineMoment.closest(".message");
    closeInlineMoment();
    message?.querySelector(".timecode")?.focus({ preventScroll: true });
  });
  document.querySelectorAll("[data-open-page]").forEach((button) => {
    button.addEventListener("click", () => selectTab(button.dataset.openPage, true));
  });
  document.querySelectorAll("[data-add-video]").forEach((button) => button.addEventListener("click", openAddDialog));
  sourceButtons.forEach((button) => button.addEventListener("click", () => selectAddSource(button.dataset.source)));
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
  for (const [list, input] of videoFilters) {
    input.addEventListener("input", () => {
      filterVideoList(list);
      list.scrollTop = 0;
    });
    if (input.form) {
      input.addEventListener("keydown", (event) => {
        if (event.key === "Enter") event.preventDefault();
      });
    }
  }
  elements.videoPlayer.addEventListener("error", () => {
    if (elements.videoPlayer.hasAttribute("src")) playbackError("Не удалось воспроизвести файл.");
  });
  elements.libraryVideoPlayer.addEventListener("error", () => {
    if (elements.libraryVideoPlayer.hasAttribute("src")) {
      libraryPlayer.onError("Не удалось воспроизвести файл.");
    }
  });
  elements.libraryAllVideos.addEventListener("click", () => selectLibraryCollection(null));
  elements.libraryDiscussCollection.addEventListener("click", discussLibraryCollection);
  elements.closeLibraryWatch.addEventListener("click", () => {
    const id = state.libraryVideoId;
    state.libraryVideoId = null;
    renderLibraryWatch();
    const card = Array.from(elements.libraryList.children)
      .find((row) => row.dataset.videoId === id && !row.classList.contains("hidden"));
    (card?.querySelector(".watch-video-button") || elements.libraryListTitle).focus();
  });
  elements.libraryOpenVideoChat.addEventListener("click", () => {
    if (!state.libraryVideoId) return;
    selectVideo(state.libraryVideoId);
    setDialogueMode("single");
    selectTab("chat", true);
  });
  elements.chatForm.addEventListener("submit", submitQuestion);
  elements.questionInput.addEventListener("keydown", (event) => {
    if (event.key !== "Enter" || event.shiftKey || event.isComposing || event.keyCode === 229) return;
    event.preventDefault();
    if (!event.repeat && !chatSubmit.disabled && elements.questionInput.value.trim()) {
      elements.chatForm.requestSubmit(chatSubmit);
    }
  });
  elements.uploadForm.addEventListener("submit", submitUpload);
  elements.youtubeForm.addEventListener("submit", submitYouTube);
  elements.uploadFile.addEventListener("change", updateUploadMode);
  elements.uploadMode.addEventListener("change", updateUploadMode);
  elements.uploadForm.addEventListener("input", () => { if (!state.adding) showText(elements.addFeedback, ""); });
  elements.youtubeForm.addEventListener("input", () => { if (!state.adding) showText(elements.addFeedback, ""); });
  elements.collectionEditor.addEventListener("change", () => {
    showText(elements.collectionError, "");
    videoFilters.get(elements.collectionVideos).value = "";
    renderCollectionEditor(true);
  });
  elements.newLibraryChat.addEventListener("click", () => createLibraryChat());
  elements.renameLibraryChat.addEventListener("click", () => {
    elements.libraryChatMenu.open = false;
    elements.renameChatInput.value = activeLibraryChat()?.title || "";
    elements.renameChatDialog.showModal();
    elements.renameChatInput.select();
  });
  elements.renameChatForm.addEventListener("submit", (event) => {
    event.preventDefault();
    const title = elements.renameChatInput.value.trim();
    if (!title) return;
    elements.renameChatDialog.close();
    updateLibraryChat({ title });
  });
  initLibraryChatDeletion();
  elements.collectionForm.addEventListener("submit", submitCollection);
  elements.generateSummary.addEventListener("click", generateSummary);
  elements.clearChat.addEventListener("click", clearChat);
  document.addEventListener("visibilitychange", syncLibrary);
  window.addEventListener("focus", syncLibrary);
  window.addEventListener("resize", fitChatPanel);
  const chatLayout = new ResizeObserver(fitChatPanel);
  for (const section of [document.querySelector(".site-header"), elements.workspaceHeader, elements.viewer, elements.groupPanel]) {
    chatLayout.observe(section);
  }
  selectTab(state.activeTab);
  try {
    await refreshVideos();
  } catch {
    populateVideoSelect();
    notify("Не удалось открыть библиотеку. Проверьте, что приложение запущено, и обновите страницу.", true);
  }
  if (state.dialogueMode === "library") await loadLibraryChats();
  else await importVideoChats();
}

init();

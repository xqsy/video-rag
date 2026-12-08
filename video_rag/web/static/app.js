const state = {
  videos: [],
  collections: [],
  selectedVideoId: localStorage.getItem("selectedVideoId") || "",
  dialogueScope: localStorage.getItem("dialogueScope") || "single",
  dialogueVideoIds: loadJson("dialogueVideoIds", []),
  activeTab: localStorage.getItem("activeTab") || "chat",
  chatByVideo: loadJson("chatByVideo", {}),
  activityTimerId: null,
  autoRefreshTimerId: null,
  refreshInFlight: null,
  youtubeApi: null,
  youtubeSession: null,
  awaitingAnswer: false,
};

const elements = {
  activityBanner: document.getElementById("activity-banner"),
  tabs: Array.from(document.querySelectorAll(".nav-button")),
  tabChat: document.getElementById("tab-chat"),
  tabLibrary: document.getElementById("tab-library"),
  videoSelect: document.getElementById("video-select"),
  dialogueScope: document.getElementById("dialogue-scope"),
  dialogueVideos: document.getElementById("dialogue-videos"),
  dialogueVideosLabel: document.getElementById("dialogue-videos-label"),
  stats: document.getElementById("stats"),
  statusText: document.getElementById("status-text"),
  videoMeta: document.getElementById("video-meta"),
  videoPlayer: document.getElementById("video-player"),
  youtubePlayer: document.getElementById("youtube-player"),
  youtubeLink: document.getElementById("youtube-link"),
  youtubeForm: document.getElementById("youtube-form"),
  youtubeUrl: document.getElementById("youtube-url"),
  youtubeAudio: document.getElementById("youtube-audio"),
  generateSummary: document.getElementById("generate-summary"),
  summaryActivity: document.getElementById("summary-activity"),
  summaryContent: document.getElementById("summary-content"),
  chatCount: document.getElementById("chat-count"),
  chatActivity: document.getElementById("chat-activity"),
  chatMessages: document.getElementById("chat-messages"),
  chatForm: document.getElementById("chat-form"),
  questionInput: document.getElementById("question-input"),
  clearChat: document.getElementById("clear-chat"),
  uploadForm: document.getElementById("upload-form"),
  uploadFile: document.getElementById("upload-file"),
  uploadProfile: document.getElementById("upload-profile"),
  uploadLanguage: document.getElementById("upload-language"),
  uploadMode: document.getElementById("upload-mode"),
  uploadCollectionField: document.getElementById("upload-collection-field"),
  uploadCollectionTitle: document.getElementById("upload-collection-title"),
  collectionForm: document.getElementById("collection-form"),
  collectionEditor: document.getElementById("collection-editor"),
  collectionTitle: document.getElementById("collection-title"),
  collectionVideos: document.getElementById("collection-videos"),
  openCollectionChat: document.getElementById("open-collection-chat"),
  librarySearchForm: document.getElementById("library-search-form"),
  librarySearchScope: document.getElementById("library-search-scope"),
  librarySearchQuestion: document.getElementById("library-search-question"),
  librarySearchResults: document.getElementById("library-search-results"),
  libraryCount: document.getElementById("library-count"),
  libraryList: document.getElementById("library-list"),
  chatTemplate: document.getElementById("chat-message-template"),
  libraryTemplate: document.getElementById("library-card-template"),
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

function setStatus(text, isError = false) {
  elements.statusText.textContent = text;
  elements.statusText.style.color = isError ? "#7a1111" : "";
}

function showActivity(message, persist = true) {
  if (state.activityTimerId) {
    window.clearTimeout(state.activityTimerId);
    state.activityTimerId = null;
  }
  elements.activityBanner.textContent = message;
  elements.activityBanner.classList.remove("hidden");
  if (!persist) {
    state.activityTimerId = window.setTimeout(() => {
      elements.activityBanner.classList.add("hidden");
      state.activityTimerId = null;
    }, 2200);
  }
}

function hideActivity() {
  if (state.activityTimerId) {
    window.clearTimeout(state.activityTimerId);
    state.activityTimerId = null;
  }
  elements.activityBanner.classList.add("hidden");
}

function setInlineActivity(target, message = "") {
  if (!target) {
    return;
  }
  if (!message) {
    target.textContent = "";
    target.classList.add("hidden");
    return;
  }
  target.textContent = message;
  target.classList.remove("hidden");
}

function setBusy(target, busy) {
  if (!target) {
    return;
  }
  target.disabled = busy;
}

function formatDuration(seconds) {
  if (seconds === null || seconds === undefined) {
    return "—";
  }
  const total = Math.max(0, Math.floor(Number(seconds)));
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const secs = total % 60;
  if (hours > 0) {
    return `${String(hours).padStart(2, "0")}:${String(minutes).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
  }
  return `${String(minutes).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

function getSelectedVideo() {
  return state.videos.find((video) => video.video_id === state.selectedVideoId) || null;
}

function getIndexedVideos() {
  return state.videos.filter((video) => video.status === "indexed");
}

function getDialogue() {
  const ready = getIndexedVideos().map((video) => video.video_id);
  if (state.dialogueScope === "selection") {
    const ids = state.dialogueVideoIds.filter((id) => ready.includes(id));
    return { key: `selection:${ids.slice().sort().join(",")}`, ids, payload: { video_ids: ids } };
  }
  if (state.dialogueScope !== "single") {
    const collection = state.collections.find((item) => String(item.collection_id) === state.dialogueScope);
    if (collection) {
      return {
        key: `collection:${collection.collection_id}:${collection.video_ids.slice().sort().join(",")}`,
        ids: collection.video_ids.filter((id) => ready.includes(id)),
        payload: { collection_id: collection.collection_id },
      };
    }
  }
  const id = state.selectedVideoId;
  return { key: id, ids: ready.includes(id) ? [id] : [], payload: { video_id: id } };
}

function renderDialogueControls() {
  elements.dialogueScope.replaceChildren(
    new Option("Текущее видео", "single"),
    new Option("Выбрать несколько видео", "selection"),
    ...state.collections.map((item) => new Option(item.title, item.collection_id)),
  );
  elements.dialogueScope.value = state.dialogueScope;
  if (!elements.dialogueScope.value) {
    state.dialogueScope = "single";
    elements.dialogueScope.value = "single";
    localStorage.setItem("dialogueScope", state.dialogueScope);
  }
  const selectionMode = state.dialogueScope === "selection";
  elements.dialogueVideos.classList.toggle("hidden", !selectionMode);
  elements.dialogueVideosLabel.classList.toggle("hidden", !selectionMode);
  elements.dialogueVideos.replaceChildren();
  getIndexedVideos().forEach((video) => {
    const option = new Option(video.title, video.video_id);
    option.selected = state.dialogueVideoIds.includes(video.video_id);
    elements.dialogueVideos.add(option);
  });
}

function setDialogueScope(scope) {
  state.dialogueScope = scope;
  localStorage.setItem("dialogueScope", scope);
  renderDialogueControls();
  const { ids } = getDialogue();
  if (ids.length && !ids.includes(state.selectedVideoId)) {
    state.selectedVideoId = ids[0];
    populateVideoSelect();
  }
  renderChat();
  renderSummary();
}

function getChatItems(videoId) {
  if (!videoId) {
    return [];
  }
  state.chatByVideo[videoId] ||= [];
  return state.chatByVideo[videoId];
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

function linkTimecodes(target, videoId) {
  const walker = document.createTreeWalker(target, NodeFilter.SHOW_TEXT, {
    acceptNode: (node) => node.parentElement.closest("a, code, button")
      ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT,
  });
  const nodes = [];
  while (walker.nextNode()) nodes.push(walker.currentNode);
  const pattern = /\[((?:\d{2,}:)?\d{2}:\d{2})(?:\s*[-–—]\s*(?:\d{2,}:)?\d{2}:\d{2})?\]/g;
  nodes.forEach((node) => {
    const fragment = document.createDocumentFragment();
    let start = 0;
    for (const match of node.textContent.matchAll(pattern)) {
      fragment.append(node.textContent.slice(start, match.index));
      const button = document.createElement("button");
      button.type = "button";
      button.className = "timecode";
      button.textContent = match[0];
      button.addEventListener("click", () => jumpToCitation(match[1], videoId));
      fragment.append(button);
      start = match.index + match[0].length;
    }
    if (start) {
      fragment.append(node.textContent.slice(start));
      node.replaceWith(fragment);
    }
  });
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
  linkTimecodes(target, videoId);
  const moments = Array.from(target.querySelectorAll(".timecode"));
  for (const frame of data.frames || []) {
    const figure = document.createElement("figure");
    const caption = document.createElement("figcaption");
    const button = document.createElement("button");
    button.type = "button";
    button.className = "timecode";
    button.textContent = formatDuration(frame.seconds);
    button.addEventListener("click", () => jumpToCitation(button.textContent, videoId));
    caption.append(button, ` ${frame.description || frame.excerpt}`);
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
    (item || target).append(figure);
  }
}

function persistChat() {
  saveJson("chatByVideo", state.chatByVideo);
}

function selectTab(tab) {
  state.activeTab = tab;
  localStorage.setItem("activeTab", tab);
  elements.tabChat.classList.toggle("active", tab === "chat");
  elements.tabLibrary.classList.toggle("active", tab === "library");
  elements.tabs.forEach((button) => {
    button.classList.toggle("active", button.dataset.tab === tab);
  });
}

function updateStats() {
  const indexed = state.videos.filter((video) => video.status === "indexed").length;
  const failed = state.videos.filter((video) => video.status === "failed").length;
  const processing = state.videos.filter((video) => ["new", "processing"].includes(video.status)).length;
  elements.stats.innerHTML = "";
  [
    ["Всего", state.videos.length],
    ["Проиндексировано", indexed],
    ["В процессе", processing],
    ["Не удалось проиндексировать", failed],
  ].forEach(([label, value]) => {
    const item = document.createElement("div");
    item.className = "stat-item";
    item.innerHTML = `<span>${label}</span><strong>${value}</strong>`;
    elements.stats.appendChild(item);
  });
}

function populateVideoSelect() {
  const indexedVideos = state.videos.filter((video) => video.status === "indexed" || video.youtube_id);
  const previous = state.selectedVideoId;
  elements.videoSelect.innerHTML = "";

  if (!indexedVideos.length) {
    const option = document.createElement("option");
    option.value = "";
    option.textContent = "Нет проиндексированных видео";
    elements.videoSelect.appendChild(option);
    state.selectedVideoId = "";
    localStorage.removeItem("selectedVideoId");
    return;
  }

  if (!indexedVideos.some((video) => video.video_id === previous)) {
    state.selectedVideoId = indexedVideos[0].video_id;
  }

  indexedVideos.forEach((video) => {
    const option = document.createElement("option");
    option.value = video.video_id;
    option.textContent = `${video.title} · ${video.video_id}`;
    option.selected = video.video_id === state.selectedVideoId;
    elements.videoSelect.appendChild(option);
  });

  localStorage.setItem("selectedVideoId", state.selectedVideoId);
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

function renderVideoPlayer(video) {
  const id = video?.youtube_id;
  elements.youtubePlayer.classList.toggle("hidden", !id);
  elements.youtubeLink.classList.toggle("hidden", !id);
  elements.videoPlayer.classList.toggle("hidden", Boolean(id));
  const src = video && !id ? `/api/videos/${encodeURIComponent(video.video_id)}/file` : "";
  if (src !== (elements.videoPlayer.getAttribute("src") || "")) {
    if (src) {
      elements.videoPlayer.src = src;
    } else {
      elements.videoPlayer.removeAttribute("src");
      elements.videoPlayer.load();
    }
  }
  if (state.youtubeSession?.id === id) return;
  state.youtubeSession?.player?.destroy();
  state.youtubeSession = null;
  elements.youtubePlayer.replaceChildren();
  if (!id) return;

  const session = { id, player: null, ready: false, pendingSeconds: null };
  state.youtubeSession = session;
  elements.youtubeLink.href = `https://www.youtube.com/watch?v=${id}`;
  loadYouTubeApi().then((api) => {
    if (state.youtubeSession !== session) return;
    const mount = document.createElement("div");
    elements.youtubePlayer.append(mount);
    session.player = new api.Player(mount, {
      videoId: id,
      playerVars: { origin: window.location.origin, playsinline: 1 },
      events: {
        onReady: () => {
          session.ready = true;
          if (session.pendingSeconds !== null) seekYouTube(session, session.pendingSeconds);
        },
        onError: () => {
          if (state.youtubeSession === session) setStatus("Видео недоступно во встроенном плеере. Откройте его на YouTube.", true);
        },
      },
    });
  }).catch((error) => {
    if (state.youtubeSession === session) setStatus(error.message, true);
  });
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
  const video = getSelectedVideo();
  const dialogue = getDialogue();
  const chatItems = getChatItems(dialogue.key);
  elements.chatMessages.innerHTML = "";
  elements.chatCount.textContent = `${chatItems.length} сообщений`;
  renderVideoPlayer(video);
  elements.generateSummary.disabled = video?.status !== "indexed";
  elements.chatForm.querySelector("button[type='submit']").disabled = !dialogue.ids.length || state.awaitingAnswer;

  if (!video) {
    elements.chatMessages.className = "chat-messages empty";
    elements.chatMessages.textContent = "Сначала выберите проиндексированное видео.";
    elements.videoMeta.textContent = "Нет выбранного видео";
    setInlineActivity(elements.chatActivity);
    return;
  }

  elements.chatMessages.className = "chat-messages";
  elements.videoMeta.textContent = `${video.status} · ${formatDuration(video.duration_seconds)} · ${video.language || "язык не определён"}`;
  if (!chatItems.length) {
    elements.chatMessages.className = "chat-messages empty";
    elements.chatMessages.textContent = "Задайте первый вопрос по видео.";
    return;
  }

  chatItems.forEach((item) => {
    const fragment = elements.chatTemplate.content.cloneNode(true);
    const root = fragment.querySelector(".message");
    const role = fragment.querySelector(".message-role");
    const content = fragment.querySelector(".message-content");
    const citations = fragment.querySelector(".message-citations");
    root.classList.add(item.role);
    role.textContent = item.role === "user" ? "Вы" : "Ассистент";
    if (item.role === "assistant") {
      renderMarkdown(content, item.content);
    } else {
      renderPlain(content, item.content);
    }
    if (item.role === "assistant" && Array.isArray(item.citations)) {
      item.citations.forEach((citation) => {
        const button = document.createElement("button");
        button.type = "button";
        button.className = "secondary";
        button.textContent = `▶ ${citation}`;
        button.addEventListener("click", () => jumpToCitation(citation));
        citations.appendChild(button);
      });
    }
    if (item.role === "assistant") {
      for (const source of item.sources || []) citations.append(sourceButton(source));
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
        const jump = document.createElement("button");
        jump.type = "button";
        jump.className = "timecode";
        jump.textContent = formatDuration(frame.seconds);
        jump.addEventListener("click", () => jumpToCitation(jump.textContent, frame.video_id));
        caption.append(jump);
        figure.append(link, caption);
        content.append(figure);
      }
    }
    elements.chatMessages.appendChild(fragment);
  });
  elements.chatMessages.scrollTop = elements.chatMessages.scrollHeight;
}

async function renderSummary() {
  const video = getSelectedVideo();
  if (!video) {
    elements.summaryContent.className = "summary-content empty";
    renderPlain(elements.summaryContent, "Сначала выберите видео.");
    setInlineActivity(elements.summaryActivity);
    return;
  }

  try {
    const response = await fetch(`/api/videos/${encodeURIComponent(video.video_id)}/summary`);
    const data = await handleJson(response);
    if (getSelectedVideo()?.video_id !== video.video_id) return;
    if (!data.summary) {
      elements.summaryContent.className = "summary-content empty";
      renderPlain(elements.summaryContent, "Конспект ещё не сгенерирован.");
      return;
    }
    renderSummaryContent(data, video.video_id);
  } catch (error) {
    elements.summaryContent.className = "summary-content empty";
    renderPlain(elements.summaryContent, error.message);
  }
}

function renderLibrary() {
  const statuses = { new: "в очереди", processing: "обрабатывается", indexed: "готово", failed: "ошибка" };
  elements.libraryCount.textContent = String(state.videos.length);
  elements.libraryList.innerHTML = "";
  if (!state.videos.length) {
    elements.libraryList.className = "library-list empty";
    elements.libraryList.textContent = "Библиотека пуста.";
    return;
  }

  elements.libraryList.className = "library-list";
  state.videos.forEach((video) => {
    const fragment = elements.libraryTemplate.content.cloneNode(true);
    const card = fragment.querySelector(".library-card");
    const title = fragment.querySelector(".library-title");
    const meta = fragment.querySelector(".library-meta");
    const path = fragment.querySelector(".library-path");
    const openChatButton = fragment.querySelector(".open-chat-button");
    const reindexProfile = fragment.querySelector(".reindex-profile");
    const reindexButton = fragment.querySelector(".reindex-button");
    const topicButton = fragment.querySelector(".topic-button");
    const deleteButton = fragment.querySelector(".delete-button");
    const downloadJson = fragment.querySelector(".download-json");
    const downloadSrt = fragment.querySelector(".download-srt");

    title.textContent = video.title;
    meta.textContent = `${statuses[video.status]} · ${formatDuration(video.duration_seconds)} · ${video.language || "язык не определён"}`;
    path.textContent = video.youtube_id ? `https://www.youtube.com/watch?v=${video.youtube_id}` : video.source_path;
    const error = fragment.querySelector(".library-error");
    error.textContent = video.error || video.visual_error || "";
    error.classList.toggle("hidden", !error.textContent);
    reindexProfile.value = video.profile || "draft";
    reindexButton.disabled = ["new", "processing"].includes(video.status);
    reindexButton.textContent = video.status === "failed" ? "Повторить обработку" : "Переиндексировать";
    deleteButton.disabled = video.status === "processing";
    topicButton.classList.toggle("hidden", video.status !== "indexed");
    const topic = state.collections.find((item) => item.thematic && item.video_ids.includes(video.video_id));
    if (topic) {
      meta.textContent += ` · ${topic.title}`;
      topicButton.classList.add("hidden");
    }
    openChatButton.disabled = video.status !== "indexed" && !video.youtube_id;
    if (video.youtube_id && video.status === "failed") {
      const original = document.createElement("button");
      original.className = "secondary";
      original.textContent = "Загрузить исходный файл";
      original.addEventListener("click", () => uploadOriginal(video));
      error.after(original);
    }
    openChatButton.addEventListener("click", () => {
      state.selectedVideoId = video.video_id;
      localStorage.setItem("selectedVideoId", state.selectedVideoId);
      populateVideoSelect();
      setDialogueScope("single");
      selectTab("chat");
      setStatus(`Открыто видео: ${video.title}`);
    });

    reindexButton.addEventListener("click", async () => {
      setBusy(reindexButton, true);
      try {
        await apiJson(`/api/videos/${encodeURIComponent(video.video_id)}/retry`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ profile: reindexProfile.value }),
        });
        setStatus(`Видео добавлено в очередь: ${video.title}`);
        await refreshVideos();
      } catch (error) {
        hideActivity();
        setStatus(error.message, true);
      } finally {
        setBusy(reindexButton, false);
      }
    });

    topicButton.addEventListener("click", async () => {
      setBusy(topicButton, true);
      try {
        setStatus("Определяю тему видео…");
        const collection = await apiJson(`/api/videos/${encodeURIComponent(video.video_id)}/topic`, {
          method: "POST",
        });
        await refreshVideos();
        setStatus(`Тематическая подборка: ${collection.title}`);
      } catch (error) {
        setStatus(error.message, true);
      } finally {
        setBusy(topicButton, false);
      }
    });

    deleteButton.addEventListener("click", async () => {
      const confirmed = window.confirm(`Удалить видео "${video.title}"?`);
      if (!confirmed) {
        return;
      }
      setBusy(deleteButton, true);
      showActivity(`Удаляю видео: ${video.title}...`);
      try {
        await apiJson(`/api/videos/${encodeURIComponent(video.video_id)}`, { method: "DELETE" });
        delete state.chatByVideo[video.video_id];
        persistChat();
        if (state.selectedVideoId === video.video_id) {
          state.selectedVideoId = "";
        }
        setStatus(`Видео удалено: ${video.title}`);
        await refreshVideos();
        showActivity(`Видео удалено: ${video.title}`, false);
      } catch (error) {
        hideActivity();
        setStatus(error.message, true);
      } finally {
        setBusy(deleteButton, false);
      }
    });

    downloadJson.href = `/api/videos/${encodeURIComponent(video.video_id)}/transcript/json`;
    downloadJson.setAttribute("download", `${video.video_id}.json`);
    downloadSrt.href = `/api/videos/${encodeURIComponent(video.video_id)}/transcript/srt`;
    downloadSrt.setAttribute("download", `${video.video_id}.srt`);

    card.dataset.videoId = video.video_id;
    elements.libraryList.appendChild(fragment);
  });
}

function selectedValues(select) {
  return Array.from(select.selectedOptions, (option) => option.value);
}

function renderCollectionEditor(loadCollection = false) {
  const id = elements.collectionEditor.value;
  const collection = state.collections.find((item) => String(item.collection_id) === id);
  const selected = loadCollection ? (collection?.video_ids || []) : selectedValues(elements.collectionVideos);
  elements.collectionEditor.replaceChildren(new Option("Новая подборка", ""));
  state.collections.forEach((item) => {
    elements.collectionEditor.add(new Option(item.title, item.collection_id));
  });
  elements.collectionEditor.value = collection ? id : "";
  if (loadCollection) {
    elements.collectionTitle.value = collection?.title || "";
  }
  elements.openCollectionChat.disabled = !collection;
  elements.collectionVideos.replaceChildren();
  state.videos.forEach((video) => {
    const option = new Option(video.title, video.video_id);
    option.selected = selected.includes(video.video_id);
    elements.collectionVideos.add(option);
  });
  const searchScope = elements.librarySearchScope.value;
  elements.librarySearchScope.replaceChildren(
    new Option("Вся библиотека", ""), new Option("Видео текущего диалога", "dialogue"),
  );
  state.collections.forEach((item) => {
    elements.librarySearchScope.add(new Option(item.title, item.collection_id));
  });
  if ([...elements.librarySearchScope.options].some((option) => option.value === searchScope)) {
    elements.librarySearchScope.value = searchScope;
  }
}

async function submitCollection(event) {
  event.preventDefault();
  const id = elements.collectionEditor.value;
  const title = elements.collectionTitle.value.trim();
  if (!title) {
    setStatus("Укажите название подборки.", true);
    return;
  }
  try {
    const collection = await apiJson(id ? `/api/collections/${id}` : "/api/collections", {
      method: id ? "PUT" : "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title, video_ids: selectedValues(elements.collectionVideos) }),
    });
    await refreshVideos();
    elements.collectionEditor.value = String(collection.collection_id);
    renderCollectionEditor(true);
    setStatus(`Подборка сохранена: ${collection.title}`);
  } catch (error) {
    setStatus(error.message, true);
  }
}

async function jumpToCitation(citation, videoId = state.selectedVideoId) {
  const video = state.videos.find((item) => item.video_id === videoId);
  if (!video) {
    setStatus("Видео больше не доступно.", true);
    return;
  }
  try {
    if (state.selectedVideoId !== videoId || state.activeTab !== "chat") {
      state.selectedVideoId = videoId;
      populateVideoSelect();
      selectTab("chat");
      renderChat();
      renderSummary();
    }
    const data = await apiJson(`/api/videos/${encodeURIComponent(video.video_id)}/jump/${encodeURIComponent(citation)}`);
    if (state.selectedVideoId !== videoId) return;
    if (video.youtube_id) {
      const session = state.youtubeSession;
      if (session?.id === video.youtube_id) seekYouTube(session, Number(data.seconds));
      return;
    }
    elements.videoPlayer.currentTime = Number(data.seconds || 0);
    elements.videoPlayer.play().catch(() => {});
  } catch (error) {
    setStatus(error.message, true);
  }
}

function sourceButton(source) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "secondary";
  const timecode = formatDuration(source.seconds);
  button.textContent = `${source.title} · ${timecode}`;
  button.addEventListener("click", () => jumpToCitation(timecode, source.video_id));
  return button;
}

async function submitLibrarySearch(event) {
  event.preventDefault();
  const question = elements.librarySearchQuestion.value.trim();
  if (!question) return;
  const button = elements.librarySearchForm.querySelector("button");
  const scope = elements.librarySearchScope.value;
  setBusy(button, true);
  elements.librarySearchResults.textContent = "Ищу подходящие моменты…";
  try {
    const payload = scope === "dialogue" ? { video_ids: getDialogue().ids }
      : (scope ? { collection_id: Number(scope) } : {});
    const hits = await apiJson("/api/library/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, ...payload }),
    });
    elements.librarySearchResults.replaceChildren();
    if (!hits.length) elements.librarySearchResults.textContent = "Подходящих моментов не найдено.";
    hits.forEach((hit) => {
      const card = document.createElement("article");
      card.className = "library-card";
      const excerpt = document.createElement("p");
      excerpt.textContent = hit.text;
      card.append(sourceButton(hit), excerpt);
      if (hit.frame_id) {
        const figure = document.createElement("figure");
        figure.className = "key-frame";
        figure.append(frameImage({ ...hit, description: hit.text }, hit.video_id));
        card.append(figure);
      }
      elements.librarySearchResults.append(card);
    });
  } catch (error) {
    elements.librarySearchResults.textContent = error.message;
  } finally {
    setBusy(button, false);
  }
}

function buildHistoryPairs(chatItems) {
  const history = [];
  let pendingQuestion = null;
  chatItems.forEach((item) => {
    if (item.role === "user") {
      pendingQuestion = item.content;
      return;
    }
    if (item.role === "assistant" && pendingQuestion) {
      const sources = (item.sources || []).map((source) => `«${source.title}» [${formatDuration(source.seconds)}]`);
      history.push({
        question: pendingQuestion,
        answer: sources.length ? `${item.content}\nИсточники: ${sources.join(", ")}` : item.content,
      });
      pendingQuestion = null;
    }
  });
  return history;
}

async function handleJson(response) {
  const contentType = response.headers.get("content-type") || "";
  const data = contentType.includes("application/json") ? await response.json() : null;
  if (!response.ok) {
    throw new Error(data?.detail || `HTTP ${response.status}`);
  }
  return data;
}

async function apiJson(url, options = {}) {
  const response = await fetch(url, options);
  return handleJson(response);
}

async function refreshVideos(options = {}) {
  const { silent = false } = options;
  if (state.refreshInFlight) {
    await state.refreshInFlight;
    if (silent) return;
  }
  if (!silent) {
    showActivity("Обновляю библиотеку и список видео...");
  }
  state.refreshInFlight = (async () => {
    const [videos, collections] = await Promise.all([apiJson("/api/videos"), apiJson("/api/collections")]);
    if (silent && JSON.stringify([videos, collections]) === JSON.stringify([state.videos, state.collections])) {
      return;
    }
    state.videos = videos;
    state.collections = collections;
    updateStats();
    populateVideoSelect();
    renderLibrary();
    renderCollectionEditor();
    renderDialogueControls();
    renderChat();
    await renderSummary();
  })();
  try {
    await state.refreshInFlight;
  } finally {
    state.refreshInFlight = null;
    if (!silent) {
      hideActivity();
    }
  }
}

function startAutoRefresh() {
  if (state.autoRefreshTimerId) {
    window.clearInterval(state.autoRefreshTimerId);
  }
  state.autoRefreshTimerId = window.setInterval(() => {
    if (document.hidden) {
      return;
    }
    refreshVideos({ silent: true }).catch((error) => {
      setStatus(error.message, true);
    });
  }, 3000);
}

async function syncOnVisibilityChange() {
  if (document.hidden) {
    return;
  }
  try {
    await refreshVideos({ silent: true });
  } catch (error) {
    setStatus(error.message, true);
  }
}

async function submitQuestion(event) {
  event.preventDefault();
  if (state.awaitingAnswer) return;
  const dialogue = getDialogue();
  const question = elements.questionInput.value.trim();
  if (!dialogue.ids.length) {
    setStatus("Выберите область с проиндексированными видео.", true);
    return;
  }
  if (!question) {
    setStatus("Введите вопрос.", true);
    return;
  }

  const chatItems = getChatItems(dialogue.key);
  state.awaitingAnswer = true;
  chatItems.push({ role: "user", content: question });
  persistChat();
  renderChat();
  elements.questionInput.value = "";
  setBusy(elements.chatForm.querySelector("button[type='submit']"), true);
  setInlineActivity(elements.chatActivity, "Генерирую ответ по выбранным материалам...");
  showActivity("Генерируется ответ в чате...");
  setStatus("Ищу ответ по видео...");

  try {
    const payload = {
      ...dialogue.payload,
      question,
      history: buildHistoryPairs(chatItems.slice(0, -1)),
    };
    const answer = await apiJson("/api/chat/answer", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    chatItems.push({
      role: "assistant", content: answer.answer_text,
      citations: answer.citations || [], frames: answer.frames || [], sources: answer.sources || [],
    });
    persistChat();
    setInlineActivity(elements.chatActivity);
    renderChat();
    showActivity("Ответ в чате готов.", false);
    setStatus("Ответ готов.");
  } catch (error) {
    chatItems.pop();
    persistChat();
    setInlineActivity(elements.chatActivity);
    renderChat();
    hideActivity();
    setStatus(error.message, true);
  } finally {
    setInlineActivity(elements.chatActivity);
    state.awaitingAnswer = false;
    renderChat();
  }
}

async function submitUpload(event) {
  event.preventDefault();
  const files = Array.from(elements.uploadFile.files);
  const title = elements.uploadMode.value === "collection" ? elements.uploadCollectionTitle.value.trim() : "";
  if (!files.length || (elements.uploadMode.value === "collection" && !title)) {
    setStatus("Выберите файлы и укажите название, если создаёте подборку.", true);
    return;
  }

  const formData = new FormData();
  files.forEach((file) => formData.append("files", file));
  formData.append("collection_title", title);
  formData.append("profile", elements.uploadProfile.value);
  formData.append("language", elements.uploadLanguage.value.trim());

  const submitButton = elements.uploadForm.querySelector("button[type='submit']");
  setBusy(submitButton, true);
  showActivity("Загружаю файлы...");
  try {
    const videos = await apiJson("/api/videos/batch", {
      method: "POST",
      body: formData,
    });
    elements.uploadForm.reset();
    updateUploadMode();
    await refreshVideos();
    setStatus(`Файлов в очереди на обработку: ${videos.length}.`);
  } catch (error) {
    hideActivity();
    setStatus(error.message, true);
  } finally {
    setBusy(submitButton, false);
  }
}

function updateUploadMode() {
  const required = elements.uploadMode.value === "collection";
  elements.uploadCollectionField.classList.toggle("hidden", !required);
  elements.uploadCollectionTitle.required = required;
}

async function submitYouTube(event) {
  event.preventDefault();
  const button = elements.youtubeForm.querySelector("button");
  setBusy(button, true);
  try {
    await apiJson("/api/videos/youtube", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url: elements.youtubeUrl.value, allow_audio_download: elements.youtubeAudio.checked }),
    });
    elements.youtubeForm.reset();
    await refreshVideos();
    setStatus("Ролик YouTube добавлен в очередь.");
  } catch (error) {
    setStatus(error.message, true);
  } finally {
    setBusy(button, false);
  }
}

function uploadOriginal(video) {
  const input = document.createElement("input");
  input.type = "file";
  input.accept = "audio/*,video/*,.mkv";
  input.addEventListener("change", async () => {
    if (!input.files.length) return;
    const body = new FormData();
    body.append("file", input.files[0]);
    try {
      await apiJson(`/api/videos/${encodeURIComponent(video.video_id)}/original`, { method: "POST", body });
      await refreshVideos();
      setStatus("Исходный файл добавлен в очередь.");
    } catch (error) {
      setStatus(error.message, true);
    }
  });
  input.click();
}

async function generateSummary() {
  const video = getSelectedVideo();
  if (!video) {
    setStatus("Сначала выберите видео.", true);
    return;
  }
  setBusy(elements.generateSummary, true);
  setInlineActivity(elements.summaryActivity, "Генерирую конспект по всему видео...");
  showActivity("Генерируется конспект...");
  setStatus("Генерирую конспект...");
  try {
    const data = await apiJson(`/api/videos/${encodeURIComponent(video.video_id)}/summary`, {
      method: "POST",
    });
    if (getSelectedVideo()?.video_id === video.video_id) renderSummaryContent(data, video.video_id);
    setInlineActivity(elements.summaryActivity);
    showActivity("Конспект готов.", false);
    setStatus("Конспект готов.");
  } catch (error) {
    setInlineActivity(elements.summaryActivity);
    hideActivity();
    setStatus(error.message, true);
  } finally {
    setInlineActivity(elements.summaryActivity);
    setBusy(elements.generateSummary, false);
  }
}

function clearChat() {
  const { key } = getDialogue();
  if (!key || state.awaitingAnswer) {
    return;
  }
  state.chatByVideo[key] = [];
  persistChat();
  renderChat();
  setStatus("История очищена.");
}

function attachEvents() {
  elements.tabs.forEach((button) => {
    button.addEventListener("click", () => selectTab(button.dataset.tab));
  });
  elements.videoSelect.addEventListener("change", async (event) => {
    state.selectedVideoId = event.target.value;
    localStorage.setItem("selectedVideoId", state.selectedVideoId);
    renderChat();
    await renderSummary();
  });
  document.addEventListener("visibilitychange", syncOnVisibilityChange);
  window.addEventListener("focus", syncOnVisibilityChange);
  elements.chatForm.addEventListener("submit", submitQuestion);
  elements.uploadForm.addEventListener("submit", submitUpload);
  elements.youtubeForm.addEventListener("submit", submitYouTube);
  elements.uploadMode.addEventListener("change", updateUploadMode);
  elements.collectionEditor.addEventListener("change", () => renderCollectionEditor(true));
  elements.openCollectionChat.addEventListener("click", () => {
    setDialogueScope(elements.collectionEditor.value);
    selectTab("chat");
  });
  elements.dialogueScope.addEventListener("change", () => setDialogueScope(elements.dialogueScope.value));
  elements.dialogueVideos.addEventListener("change", () => {
    state.dialogueVideoIds = selectedValues(elements.dialogueVideos);
    saveJson("dialogueVideoIds", state.dialogueVideoIds);
    setDialogueScope("selection");
  });
  elements.collectionForm.addEventListener("submit", submitCollection);
  elements.librarySearchForm.addEventListener("submit", submitLibrarySearch);
  elements.generateSummary.addEventListener("click", generateSummary);
  elements.clearChat.addEventListener("click", clearChat);
}

async function init() {
  attachEvents();
  startAutoRefresh();
  selectTab(state.activeTab);
  setStatus("Загружаю библиотеку...");
  try {
    await refreshVideos();
    setStatus("Готово.");
  } catch (error) {
    setStatus(error.message, true);
  }
}

init();

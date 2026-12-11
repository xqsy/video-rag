import { createChatPlayback } from "./chat-playback.js";
import { createChatView } from "./chat-view.js";
import { createLibraryChatController } from "./library-chat.js";
import { createLibraryController } from "./library.js";
import { getSelectedVideo, rememberComposer, restoreComposer, state } from "./state.js";
import { createSummaryPanel } from "./summary-panel.js";
import { elements, notify, videoFilters } from "./ui.js";
import { createVideoChatController } from "./video-chat.js";
import { filterVideoList } from "./video-list.js";
import { createVideoPicker } from "./video-picker.js";

const tabs = document.querySelectorAll("[data-tab]");
const modeButtons = document.querySelectorAll("[data-dialogue-mode]");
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

function selectTab(tab, moveFocus = false) {
  const changed = state.activeTab !== tab;
  if (tab !== "chat") closeInlineMoment();
  if (changed) {
    if (state.activeTab === "chat") {
      state.seekRequest++;
      playback.pause();
    } else {
      pauseLibraryPlayback();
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

async function discussLibraryCollection(collection) {
  setDialogueMode("library");
  selectTab("chat", true);
  await loadLibraryChats();
  const existing = state.libraryChats.find((chat) => chat.scope.collection_id === collection.collection_id);
  if (existing) await openLibraryChat(existing.chat_id);
  else if (!state.libraryChatsError) await createLibraryChat({ collection_id: collection.collection_id }, collection.title);
}

async function init() {
  tabs.forEach((button) => button.addEventListener("click", () => selectTab(button.dataset.tab, true)));
  document.querySelectorAll("[data-dialogue-mode]").forEach((button) => button.addEventListener("click", () => {
    setDialogueMode(button.dataset.dialogueMode);
    if (state.dialogueMode === "library") loadLibraryChats();
  }));
  document.querySelectorAll("[data-open-page]").forEach((button) => {
    button.addEventListener("click", () => selectTab(button.dataset.openPage, true));
  });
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
  elements.chatForm.addEventListener("submit", (event) => {
    event.preventDefault();
    if (state.dialogueMode === "library") submitLibraryQuestion();
    else submitVideoQuestion();
  });
  const chatSubmit = elements.chatForm.querySelector("button");
  elements.questionInput.addEventListener("keydown", (event) => {
    if (event.key !== "Enter" || event.shiftKey || event.isComposing || event.keyCode === 229) return;
    event.preventDefault();
    if (!event.repeat && !chatSubmit.disabled && elements.questionInput.value.trim()) {
      elements.chatForm.requestSubmit(chatSubmit);
    }
  });
  bindLibraryChatEvents();
  elements.generateSummary.addEventListener("click", generateSummary);
  elements.clearChat.addEventListener("click", clearChat);
  playback.bindEvents();
  picker.bindEvents();
  chatView.bindLayout();
  bindLibraryEvents();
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

const playback = createChatPlayback({
  selectVideo: (id) => selectVideo(id),
  selectSingleMode: () => setDialogueMode("single"),
  showChatTab: () => selectTab("chat"),
});
const { closeInlineMoment } = playback;

const picker = createVideoPicker((changed) => {
  loadSelectedVideoChat();
  renderChat();
  if (changed) renderSummary();
});
const { populateVideoSelect, selectVideo } = picker;

const chatView = createChatView(playback, {
  getChatItems: (key) => getChatItems(key),
  libraryChatItems: (id) => libraryChatItems(id),
  openLibraryCollection: (id) => openLibraryCollection(id),
});
const { renderChat } = chatView;

const {
  clearChat, getChatItems, importVideoChats, loadSelectedVideoChat, removeVideoChat, submitVideoQuestion,
} = createVideoChatController(renderChat);

const {
  bindEvents: bindLibraryEvents,
  openLibraryCollection,
  pausePlayback: pauseLibraryPlayback,
  processedVideoAction,
  refreshAfterMutation,
  refreshVideos,
} = createLibraryController({
  selectTab,
  onVideoListUpdated: populateVideoSelect,
  onLibraryUpdated: (previousVideo, firstLoad) => {
    loadSelectedVideoChat();
    renderChat();
    if (firstLoad || JSON.stringify(previousVideo) !== JSON.stringify(getSelectedVideo())) renderSummary();
  },
  onVideoDeleted: removeVideoChat,
  onOpenVideoChat: (id) => {
    selectVideo(id);
    setDialogueMode("single");
    selectTab("chat", true);
  },
  onDiscussCollection: discussLibraryCollection,
});

const {
  createLibraryChat,
  bindEvents: bindLibraryChatEvents,
  libraryChatItems,
  loadLibraryChats,
  openLibraryChat,
  submitLibraryQuestion,
} = createLibraryChatController({
  activateLibraryChat: () => {
    setDialogueMode("library");
    selectTab("chat", true);
  },
  closeInlineMoment,
  importVideoChats,
  refreshAfterMutation,
  refreshVideos,
  renderChat,
});

const { renderSummary, generateSummary } = createSummaryPanel(playback, {
  processedVideoAction, refreshAfterMutation,
});

init();

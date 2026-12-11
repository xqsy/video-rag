import { loadJson } from "./browser-storage.js";
import { elements } from "./ui.js";

export const state = {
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
  previewVideoId: null,
  seekRequest: 0,
  answerKey: null,
  chatError: null,
  summariesInProgress: new Set(),
  summaryRequest: 0,
  adding: false,
  videoActions: new Set(),
};

export function getSelectedVideo() {
  return state.videos.find((video) => video.video_id === state.selectedVideoId) || null;
}

export function getIndexedVideos() {
  return state.videos.filter((video) => video.status === "indexed");
}

export function getDialogue() {
  const ready = getIndexedVideos().map((video) => video.video_id);
  if (state.dialogueMode === "library") {
    const chat = activeLibraryChat();
    return { key: chat ? `library:${chat.chat_id}` : "library", ids: ready, chat };
  }
  const id = state.selectedVideoId;
  return { key: id, ids: ready.includes(id) ? [id] : [] };
}

export function activeLibraryChat() {
  return state.libraryChats.find((chat) => chat.chat_id === state.activeLibraryChatId);
}

export function rememberComposer() {
  state.libraryChatDrafts.set(getDialogue().key, elements.questionInput.value);
}

export function restoreComposer() {
  elements.questionInput.value = state.libraryChatDrafts.get(getDialogue().key) || "";
}

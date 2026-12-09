function libraryChatRequest(url, method, data) {
  return apiJson(url, {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  });
}

function activeLibraryChat() {
  return state.libraryChats.find((chat) => chat.chat_id === state.activeLibraryChatId);
}

function rememberComposer() {
  state.libraryChatDrafts.set(getDialogue().key, elements.questionInput.value);
}

function restoreComposer() {
  elements.questionInput.value = state.libraryChatDrafts.get(getDialogue().key) || "";
}

function newLibraryRequestId() {
  return Array.from(crypto.getRandomValues(new Uint8Array(16)), (byte) => byte.toString(16).padStart(2, "0")).join("");
}

function renderLibraryChats() {
  const active = activeLibraryChat();
  const focused = document.activeElement?.dataset.libraryChatId;
  const scroll = elements.libraryChatList.scrollTop;
  elements.newLibraryChat.disabled = Boolean(state.libraryChatsRequest || state.creatingLibraryChat);
  elements.libraryChatList.replaceChildren(...state.libraryChats.map((chat) => {
    const row = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";
    button.dataset.libraryChatId = chat.chat_id;
    button.textContent = chat.title;
    button.title = chat.title;
    if (chat.chat_id === active?.chat_id) button.setAttribute("aria-current", "true");
    button.addEventListener("click", () => openLibraryChat(chat.chat_id));
    row.append(button);
    return row;
  }));
  elements.libraryChatList.scrollTop = scroll;
  if (focused) {
    [...elements.libraryChatList.querySelectorAll("button")]
      .find((button) => button.dataset.libraryChatId === focused)?.focus({ preventScroll: true });
  }
  showText(elements.libraryChatStatus, state.libraryChatsError || (state.libraryChatsRequest && !state.libraryChats.length
    ? "Загружаю чаты…" : ""));
}

async function loadLibraryChats() {
  if (state.libraryChatsRequest) return state.libraryChatsRequest;
  state.libraryChatsError = "";
  state.libraryChatsRequest = (async () => {
    if (!state.libraryLoaded) await refreshVideos().catch(() => {});
    await importGroupedChats();
    const chats = await apiJson("/api/library/chats");
    state.libraryChats = chats.filter((chat) => !state.deletedLibraryChats.has(chat.chat_id));
    if (state.dialogueMode === "library") {
      const selected = activeLibraryChat() || state.libraryChats[0];
      if (selected) await openLibraryChat(selected.chat_id);
      else selectLibraryChat(null);
    }
  })();
  renderLibraryChats();
  try {
    await state.libraryChatsRequest;
  } catch (error) {
    state.libraryChatsError = actionError(error, "Не удалось загрузить чаты. Открой раздел ещё раз.");
  } finally {
    state.libraryChatsRequest = null;
    renderLibraryChats();
    if (state.dialogueMode === "library") renderChat();
  }
}

async function importGroupedChats() {
  let browserKey = localStorage.getItem("libraryChatImportKey");
  if (!browserKey) {
    browserKey = newLibraryRequestId();
    localStorage.setItem("libraryChatImportKey", browserKey);
  }
  const imported = new Set(loadJson("libraryChatImports", []));
  for (const [key, items] of Object.entries(state.chatByVideo)) {
    if (!/^(selection|collection):/.test(key) || imported.has(key) || !Array.isArray(items)) continue;
    const [kind, first, historicIds] = key.split(":");
    const ids = (kind === "collection" ? historicIds || "" : first).split(",").filter(Boolean);
    const collection = kind === "collection" && state.collections.find((item) => String(item.collection_id) === first);
    const matchesCollection = collection && collection.video_ids.slice().sort().join(",") === ids.slice().sort().join(",");
    const scope = matchesCollection ? { collection_id: collection.collection_id } : { video_ids: ids };
    const turns = [];
    let question = "";
    for (const item of items) {
      if (item.role === "user") question = item.content;
      if (item.role !== "assistant" || !question || !item.content) continue;
      turns.push({
        question,
        answer: {
          question, video_id: "", answer_text: item.content, cited_text: item.citedText || null,
          citations: item.citations || [], sources: item.sources || [], frames: item.frames || [],
        },
      });
      question = "";
    }
    if (!turns.length) continue;
    const title = collection?.title || turns[0].question;
    try {
      await libraryChatRequest("/api/library/chats/import", "POST", {
        import_key: `${browserKey}:${key}`, title: title.trim().slice(0, 160), scope, turns,
      });
    } catch (error) {
      if (error.status !== 410) throw error;
    }
    imported.add(key);
    saveJson("libraryChatImports", [...imported]);
  }
}

function selectLibraryChat(id) {
  if (state.activeLibraryChatId === id) return;
  rememberComposer();
  closeInlineMoment();
  elements.libraryChatMenu.open = false;
  state.activeLibraryChatId = id;
  if (id === null) localStorage.removeItem("activeLibraryChatId");
  else localStorage.setItem("activeLibraryChatId", String(id));
  restoreComposer();
}

async function openLibraryChat(id) {
  if (state.deletedLibraryChats.has(id)) return;
  selectLibraryChat(id);
  renderLibraryChats();
  if (!state.libraryChatTurns.has(id) && !state.libraryChatLoads.has(id)) {
    if (state.chatError?.key === `library:${id}`) state.chatError = null;
    const request = apiJson(`/api/library/chats/${id}`);
    state.libraryChatLoads.set(id, request);
    renderChat();
    try {
      const { chat, turns } = await request;
      if (state.deletedLibraryChats.has(id)) return;
      state.libraryChats = state.libraryChats.map((item) => item.chat_id === id ? chat : item);
      state.libraryChatTurns.set(id, turns);
    } catch (error) {
      if (state.deletedLibraryChats.has(id)) return;
      state.chatError = { key: `library:${id}`, message: actionError(error, "Не удалось открыть этот чат.") };
    } finally {
      state.libraryChatLoads.delete(id);
    }
  }
  if (state.activeLibraryChatId === id && state.dialogueMode === "library") {
    renderLibraryChats();
    renderChat();
  }
}

async function revealLibraryChat(id) {
  if (!state.libraryChats.some((chat) => chat.chat_id === id)) {
    notify("Этот чат уже удалён.", true);
    return;
  }
  setDialogueMode("library");
  selectTab("chat", true);
  await openLibraryChat(id);
  if (state.activeTab === "chat" && state.dialogueMode === "library" && state.activeLibraryChatId === id) {
    elements.chatMessages.scrollTop = elements.chatMessages.scrollHeight;
    elements.chatTitle.focus({ preventScroll: true });
  }
}

async function createLibraryChat(scope = {}, title = undefined) {
  if (state.creatingLibraryChat || state.libraryChatsRequest) return;
  state.creatingLibraryChat = true;
  renderLibraryChats();
  try {
    const chat = await libraryChatRequest("/api/library/chats", "POST", { scope, title });
    state.libraryChats.unshift(chat);
    state.libraryChatTurns.set(chat.chat_id, []);
    await openLibraryChat(chat.chat_id);
    elements.libraryChatList.scrollTop = 0;
    if (state.dialogueMode === "library" && !elements.questionInput.disabled) elements.questionInput.focus();
  } catch (error) {
    notify(actionError(error, "Не удалось создать чат."), true);
  } finally {
    state.creatingLibraryChat = false;
    renderLibraryChats();
  }
}

async function updateLibraryChat(fields) {
  const chat = activeLibraryChat();
  if (!chat || state.libraryChatChanges.has(chat.chat_id)) return;
  const id = chat.chat_id;
  state.libraryChatChanges.add(id);
  renderChat();
  try {
    const updated = await libraryChatRequest(`/api/library/chats/${id}`, "PATCH", fields);
    state.libraryChats = state.libraryChats.map((item) => item.chat_id === id ? updated : item);
    renderLibraryChats();
  } catch (error) {
    notify(actionError(error, "Не удалось обновить чат."), true);
  } finally {
    state.libraryChatChanges.delete(id);
    if (state.activeLibraryChatId === id) renderChat();
  }
}

function initLibraryChatDeletion() {
  const menu = elements.libraryChatMenu;
  const trigger = menu.querySelector("summary");
  document.addEventListener("click", (event) => {
    if (menu.open && !menu.contains(event.target)) menu.open = false;
  });
  menu.addEventListener("keydown", (event) => {
    if (event.key !== "Escape" || !menu.open) return;
    menu.open = false;
    trigger.focus();
  });
  elements.deleteLibraryChat.addEventListener("click", () => {
    const chat = activeLibraryChat();
    if (!chat) return;
    menu.open = false;
    elements.deleteChatDialog.dataset.chatId = chat.chat_id;
    elements.deleteChatDetails.textContent = `Чат «${chat.title}» и его сообщения будут удалены.`;
    elements.deleteChatDialog.showModal();
  });
  elements.deleteChatForm.addEventListener("submit", (event) => {
    event.preventDefault();
    const id = Number(elements.deleteChatDialog.dataset.chatId);
    elements.deleteChatDialog.close();
    trigger.focus({ preventScroll: true });
    if (event.submitter?.value === "delete") removeLibraryChat(id);
  });
}

async function removeLibraryChat(id) {
  if (state.libraryChatChanges.has(id)) return;
  state.libraryChatChanges.add(id);
  renderChat();
  try {
    await apiJson(`/api/library/chats/${id}`, { method: "DELETE" });
  } catch (error) {
    if (error.status !== 404) {
      notify(actionError(error, "Не удалось удалить чат."), true);
      return;
    }
  } finally {
    state.libraryChatChanges.delete(id);
    if (state.activeLibraryChatId === id) renderChat();
  }

  const active = state.activeLibraryChatId === id;
  const index = state.libraryChats.findIndex((chat) => chat.chat_id === id);
  if (active) selectLibraryChat(null);
  state.deletedLibraryChats.add(id);
  state.libraryChats = state.libraryChats.filter((chat) => chat.chat_id !== id);
  state.libraryChatTurns.delete(id);
  state.pendingLibraryQuestions.delete(id);
  state.libraryQuestionRetries.delete(id);
  const key = `library:${id}`;
  state.libraryChatDrafts.delete(key);
  if (state.chatError?.key === key) state.chatError = null;
  elements.notifications.querySelectorAll(`[data-notification-target="${key}"]`).forEach((toast) => toast.remove());

  renderLibraryChats();
  if (active && state.dialogueMode === "library") {
    const next = state.libraryChats[index] || state.libraryChats.at(-1);
    if (next) await openLibraryChat(next.chat_id);
    else renderChat();
    if (state.activeTab === "chat" && state.dialogueMode === "library") {
      const target = activeLibraryChat() ? elements.chatTitle : elements.newLibraryChat;
      target.focus({ preventScroll: true });
    }
  }
  notify("Чат удалён.");
}

function libraryChatItems(id) {
  const turns = state.libraryChatTurns.get(id) || [];
  const items = turns.flatMap(({ question, answer, collection }) => [
    { role: "user", content: question },
    {
      role: "assistant", content: answer.answer_text, citedText: answer.cited_text,
      videoId: answer.video_id, citations: answer.citations, sources: answer.sources, frames: answer.frames,
      collection,
    },
  ]);
  const pending = state.pendingLibraryQuestions.get(id);
  if (pending) items.push({ role: "user", content: pending });
  return items;
}

function videoChatContext(ids) {
  const context = {};
  for (const id of ids) {
    const pairs = buildHistoryPairs(state.chatByVideo[id] || []).slice(-20);
    if (pairs.length) context[id] = pairs.map(({ question, answer }) => ({
      question: question.slice(0, 1000), answer: answer.slice(0, 2000),
    }));
  }
  return context;
}

async function submitLibraryQuestion() {
  const { chat, ids, key } = getDialogue();
  const id = chat?.chat_id;
  const question = elements.questionInput.value.trim();
  if (!question || !state.libraryChatTurns.has(id) || state.pendingLibraryQuestions.has(id)
    || state.libraryChatChanges.has(id)) return;
  const previous = state.libraryQuestionRetries.get(id);
  const requestId = previous?.question === question ? previous.requestId : newLibraryRequestId();
  state.libraryQuestionRetries.set(id, { question, requestId });
  state.pendingLibraryQuestions.set(id, question);
  state.chatError = null;
  elements.questionInput.value = "";
  rememberComposer();
  renderChat();
  try {
    const turn = await libraryChatRequest(`/api/library/chats/${id}/turns`, "POST", {
      question, request_id: requestId, video_chats: videoChatContext(ids),
    });
    if (state.deletedLibraryChats.has(id)) return;
    state.libraryChatTurns.get(id).push(turn);
    state.libraryQuestionRetries.delete(id);
    if (turn.collection) refreshAfterMutation();
    const savedChat = state.libraryChats.find((item) => item.chat_id === id);
    const title = savedChat?.title === "Новый чат" ? question.replace(/\s+/g, " ").slice(0, 72) : savedChat?.title;
    notify("Ответ готов", false, title, {
      label: "Открыть чат", target: key, run: () => revealLibraryChat(id),
    });
    apiJson("/api/library/chats").then((chats) => {
      const current = state.libraryChats.find((item) => item.chat_id === id);
      const updated = chats.find((item) => item.chat_id === id);
      if (!updated || current !== savedChat || state.libraryChatChanges.has(id)) return;
      state.libraryChats = [updated, ...state.libraryChats.filter((item) => item.chat_id !== id)];
      renderLibraryChats();
      if (state.dialogueMode === "library") renderChat();
    }).catch(() => {});
  } catch (error) {
    if (state.deletedLibraryChats.has(id)) return;
    state.chatError = { key, message: actionError(error, "Не удалось получить ответ. Попробуй ещё раз.") };
    if (!state.libraryChatDrafts.get(key)) state.libraryChatDrafts.set(key, question);
    if (getDialogue().key === key && !elements.questionInput.value) restoreComposer();
  } finally {
    state.pendingLibraryQuestions.delete(id);
    if (state.dialogueMode === "library") renderChat();
  }
}

function renderCreatedCollection(collection) {
  const container = document.createElement("div");
  container.className = "chat-collection";
  const list = document.createElement("ul");
  for (const id of collection.video_ids) {
    const item = document.createElement("li");
    item.textContent = state.videos.find((video) => video.video_id === id)?.title || "Видео недоступно";
    list.append(item);
  }
  const button = document.createElement("button");
  button.type = "button";
  button.className = "secondary";
  button.textContent = "Открыть подборку";
  button.addEventListener("click", async () => {
    await refreshVideos().catch(() => {});
    selectTab("library", true);
    elements.collectionEditor.value = String(collection.collection_id);
    renderCollectionEditor(true);
    const tools = document.getElementById("collection-tools");
    tools.open = true;
    tools.querySelector("summary").focus();
  });
  container.append(list, button);
  return container;
}

import { activeLibraryChat, state } from "./state.js";
import { elements, showText } from "./ui.js";

export function createLibraryChatView({ createLibraryChat, openLibraryChat, removeLibraryChat, updateLibraryChat }) {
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

  function bindDeletion() {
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

  function bindEvents() {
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
    bindDeletion();
  }

  return { bindEvents, renderLibraryChats };
}

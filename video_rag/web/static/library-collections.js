import { actionError, apiJson } from "./api.js";
import { state } from "./state.js";
import { elements, notify, showText, videoFilters } from "./ui.js";
import { renderVideoChoices, selectedValues } from "./video-list.js";

export function createLibraryCollections({ selectLibraryCollection, refreshAfterMutation }) {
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

  function bindEvents() {
    elements.collectionEditor.addEventListener("change", () => {
      showText(elements.collectionError, "");
      videoFilters.get(elements.collectionVideos).value = "";
      renderCollectionEditor(true);
    });
    elements.collectionForm.addEventListener("submit", submitCollection);
  }

  return { bindEvents, renderCollections };
}

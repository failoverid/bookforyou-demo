(() => {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  const EXEC_OPTIONS = {
    catalog: [
      { value: "precomputed", label: "Precomputed Embeddings (Cepat)" },
      { value: "live", label: "Live SBERT Inference" },
    ],
    freetext: [
      { value: "modular_fast", label: "Modular Fast (TF-IDF + Ridge)" },
      { value: "closed_vocab", label: "Closed-Vocab Ridge" },
      { value: "live", label: "Live BART Zero-Shot + SBERT" },
    ],
    tropes: [
      { value: "trope_blender", label: "Trope Blender (Cepat)" },
    ],
    sample: [
      { value: "precomputed", label: "Precomputed Embeddings (Cepat)" },
      { value: "bart_zeroshot", label: "Live BART Zero-Shot" },
    ],
  };

  const CURATED_SHELVES = [
    {
      tag: "Fantasi Populer",
      title: "Akademi Sihir & Rival",
      desc: "Magic school, rivalitas sengit, dan takdir tersembunyi.",
      tropes: ["fantasy", "magic", "young adult", "supernatural"],
    },
    {
      tag: "Misteri & Tegang",
      title: "Misteri Kota Kecil",
      desc: "Rahasia kelam, detektif amatir, dan plot twist berlapis.",
      tropes: ["mystery", "thriller", "suspense", "crime"],
    },
    {
      tag: "Romansa",
      title: "Slow Burn & Drama",
      desc: "Ketegangan emosional, dinamika hubungan, dan romansa hangat.",
      tropes: ["romance", "contemporary", "chick lit", "humor"],
    },
    {
      tag: "Sci-Fi & Aksi",
      title: "Dystopia & Survival",
      desc: "Dunia pasca-kehancuran, pemberontakan, dan pertarungan hidup.",
      tropes: ["science fiction", "action", "adventure", "young adult"],
    },
    {
      tag: "Klasik & Sejarah",
      title: "Fiksi Sejarah & Epik",
      desc: "Latar masa lalu yang kaya riset dengan konflik kerajaan atau perang.",
      tropes: ["historical fiction", "historical", "fiction", "adventure"],
    },
  ];

  const COVER_PALETTES = [
    { match: ["fantasy", "magic", "paranormal", "supernatural"], bg: "linear-gradient(145deg, #312e81 0%, #581c87 100%)", label: "FANTASY" },
    { match: ["mystery", "thriller", "crime", "suspense", "horror"], bg: "linear-gradient(145deg, #7f1d1d 0%, #1e293b 100%)", label: "MYSTERY" },
    { match: ["romance", "chick lit", "erotica"], bg: "linear-gradient(145deg, #9d174d 0%, #be123c 100%)", label: "ROMANCE" },
    { match: ["science fiction", "science fiction fantasy", "action"], bg: "linear-gradient(145deg, #0f172a 0%, #0369a1 100%)", label: "SCI-FI" },
    { match: ["historical", "historical fiction"], bg: "linear-gradient(145deg, #78350f 0%, #451a03 100%)", label: "HISTORICAL" },
  ];

  const SHELF_KEY = "bfy-reading-shelf";
  const COVER_CACHE_KEY = "bfy-cover-cache";

  const state = {
    bootstrap: null,
    queryMode: "freetext",
    selectedBooks: [],
    selectedSampleQids: ["Q1"],
    selectedTropes: ["fantasy", "magic", "young adult"],
    presetsOpen: true,
    execMode: "modular_fast",
    device: "auto",
    lam: 0.5,
    topK: 10,
    viewMode: "single",
    layoutMode: "grid",
    subPanel: "sub-recs",
    evalSubPanel: "eval-offline",
    activeTropeFilter: null,
    minShared: 2,
    latencyLogScale: false,
    showSbertBaseline: false,
    lastData: null,
    poolById: new Map(),
    cardNodes: new Map(),
    isLoading: false,
    searchTimer: null,
    lastModalTrigger: null,
    activeModalItem: null,
    shelf: loadJsonStorage(SHELF_KEY, []),
    coverCache: loadJsonStorage(COVER_CACHE_KEY, {}),
    coverInflight: new Set(),
  };

  function loadJsonStorage(key, fallback) {
    try {
      const raw = localStorage.getItem(key);
      return raw ? JSON.parse(raw) : fallback;
    } catch {
      return fallback;
    }
  }

  function saveJsonStorage(key, val) {
    try {
      localStorage.setItem(key, JSON.stringify(val));
    } catch {
      // Ignore quota errors
    }
  }

  // ---------- Safe DOM & Text Helpers ----------

  function el(tag, opts = {}, ...children) {
    const node = document.createElement(tag);
    if (opts.className) node.className = opts.className;
    if (opts.text !== undefined && opts.text !== null) node.textContent = String(opts.text);
    if (opts.attrs) {
      for (const [k, v] of Object.entries(opts.attrs)) {
        if (v !== undefined && v !== null) node.setAttribute(k, String(v));
      }
    }
    if (opts.dataset) {
      for (const [k, v] of Object.entries(opts.dataset)) {
        if (v !== undefined && v !== null) node.dataset[k] = String(v);
      }
    }
    for (const child of children) {
      if (child === null || child === undefined || child === false) continue;
      if (typeof child === "string" || typeof child === "number") {
        node.appendChild(document.createTextNode(String(child)));
      } else {
        node.appendChild(child);
      }
    }
    return node;
  }

  function svgEl(tag, attrs = {}, ...children) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v !== undefined && v !== null) {
        node.setAttribute(k === "className" ? "class" : k, String(v));
      }
    }
    for (const child of children) {
      if (child) node.appendChild(child);
    }
    return node;
  }

  function clearNode(node) {
    if (node) node.replaceChildren();
  }

  function stripHtml(raw) {
    if (!raw) return "";
    const doc = new DOMParser().parseFromString(String(raw), "text/html");
    return (doc.body.textContent || "").replace(/\s+/g, " ").trim();
  }

  function fmt(num, digits = 3) {
    if (num === null || num === undefined || Number.isNaN(Number(num))) return "-";
    return Number(num).toFixed(digits);
  }

  function fmtInt(num) {
    if (num === null || num === undefined || Number.isNaN(Number(num))) return "-";
    return Number(num).toLocaleString("en-US");
  }

  function noEmDash(val) {
    return String(val ?? "").replace(/\u2014/g, "-");
  }

  function showStatus(msg, isError = false) {
    const banner = $("#demo-status-banner");
    if (!banner) return;
    if (!msg) {
      banner.hidden = true;
      banner.textContent = "";
      banner.classList.remove("is-error");
      return;
    }
    banner.hidden = false;
    banner.textContent = msg;
    banner.classList.toggle("is-error", Boolean(isError));
  }

  // ---------- Theme Toggle ----------

  function initTheme() {
    const root = document.documentElement;
    const saved = localStorage.getItem("color-scheme") || localStorage.getItem("bfy-theme");
    const sysDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
    const initial = saved === "dark" || saved === "light" ? saved : (sysDark ? "dark" : "light");
    applyTheme(initial);

    const btn = $("#theme-toggle");
    if (btn) {
      btn.addEventListener("click", () => {
        const cur = root.dataset.theme === "dark" ? "dark" : "light";
        const next = cur === "dark" ? "light" : "dark";
        localStorage.setItem("color-scheme", next);
        localStorage.setItem("bfy-theme", next);
        applyTheme(next);
      });
    }
  }

  function applyTheme(theme) {
    document.documentElement.dataset.theme = theme;
    document.documentElement.style.colorScheme = theme;
    const meta = document.querySelector('meta[name="color-scheme"]');
    if (meta) meta.setAttribute("content", theme);
    const lbl = $("#theme-toggle .theme-label");
    if (lbl) lbl.textContent = theme === "dark" ? "Light" : "Dark";
  }

  // ---------- Personal Reading Shelf (localStorage) ----------

  function isBookSaved(bookId) {
    return state.shelf.some((b) => String(b.book_id) === String(bookId));
  }

  function toggleBookShelf(item) {
    if (!item || !item.book_id) return;
    const id = String(item.book_id);
    if (isBookSaved(id)) {
      state.shelf = state.shelf.filter((b) => String(b.book_id) !== id);
    } else {
      state.shelf.unshift({
        book_id: id,
        catalog_idx: item.catalog_idx,
        title: item.title,
        n_ratings: item.n_ratings || 0,
        matched_tropes: (item.matched_tropes || []).slice(0, 4),
      });
    }
    saveJsonStorage(SHELF_KEY, state.shelf);
    syncShelfBadges();
  }

  function syncShelfBadges() {
    const cnt = $("#shelf-count");
    if (cnt) cnt.textContent = String(state.shelf.length);

    $$(".bookmark-btn[data-bid]").forEach((btn) => {
      const saved = isBookSaved(btn.dataset.bid);
      btn.classList.toggle("saved", saved);
      btn.textContent = saved ? "Tersimpan" : "+ Simpan";
    });

    const modalBtn = $("#modal-bookmark-btn");
    if (modalBtn && state.activeModalItem) {
      const saved = isBookSaved(state.activeModalItem.book_id);
      modalBtn.textContent = saved ? "Hapus dari Rak" : "+ Simpan ke Rak";
    }
  }

  function renderShelfModalBody() {
    const body = $("#shelf-modal-body");
    if (!body) return;
    clearNode(body);
    if (!state.shelf.length) {
      body.appendChild(el("div", { className: "empty-state", text: "Rak bacaan masih kosong. Klik '+ Simpan' di kartu buku mana saja." }));
      return;
    }

    state.shelf.forEach((b) => {
      const simBtn = el("button", { className: "btn-secondary btn-sm", text: "Cari Mirip", attrs: { type: "button" } });
      simBtn.addEventListener("click", () => {
        $("#shelf-modal")?.close();
        triggerSimilarSearch(b);
      });

      const grLink = el("a", {
        className: "btn-ghost btn-sm",
        text: "Goodreads",
        attrs: {
          href: `https://www.goodreads.com/book/show/${encodeURIComponent(b.book_id)}`,
          target: "_blank",
          rel: "noopener noreferrer",
        },
      });

      const rmBtn = el("button", { className: "btn-ghost btn-sm", text: "Hapus", attrs: { type: "button" } });
      rmBtn.addEventListener("click", () => {
        state.shelf = state.shelf.filter((x) => String(x.book_id) !== String(b.book_id));
        saveJsonStorage(SHELF_KEY, state.shelf);
        syncShelfBadges();
        renderShelfModalBody();
      });

      body.appendChild(
        el(
          "div",
          { className: "shelf-item" },
          el(
            "div",
            { className: "shelf-item-info" },
            el("strong", { text: b.title }),
            el("div", { className: "muted", text: `${fmtInt(b.n_ratings)} ratings | ${(b.matched_tropes || []).map((t) => `#${t}`).join(" ")}` })
          ),
          el("div", { className: "shelf-item-actions" }, simBtn, grLink, rmBtn)
        )
      );
    });
  }

  function initShelfModal() {
    syncShelfBadges();
    const openBtn = $("#open-shelf-btn");
    const dlg = $("#shelf-modal");
    const clearBtn = $("#clear-shelf-btn");

    if (openBtn && dlg) {
      openBtn.addEventListener("click", () => {
        renderShelfModalBody();
        if (typeof dlg.showModal === "function") dlg.showModal();
        else dlg.setAttribute("open", "");
      });
      dlg.addEventListener("click", (e) => {
        if (e.target === dlg) dlg.close("backdrop");
      });
    }
    if (clearBtn) {
      clearBtn.addEventListener("click", () => {
        state.shelf = [];
        saveJsonStorage(SHELF_KEY, state.shelf);
        syncShelfBadges();
        renderShelfModalBody();
      });
    }
  }

  // ---------- Book Covers (Generative 2:3 + Lazy Open Library Upgrade) ----------

  function pickCoverPalette(item) {
    const tags = new Set([...(item.matched_tropes || []), ...(item.extra_tropes || [])].map((t) => String(t).toLowerCase()));
    for (const p of COVER_PALETTES) {
      if (p.match.some((m) => tags.has(m))) return p;
    }
    return { bg: "linear-gradient(145deg, #065f46 0%, #0f766e 100%)", label: "BOOKFORYOU" };
  }

  function cleanBookTitleForCoverLookup(title) {
    return String(title || "").replace(/\s*\([^)]*#\d+[^)]*\)\s*$/g, "").trim();
  }

  function upgradeCoverWithOpenLibrary(item, imgEl) {
    const cacheKey = String(item.book_id || item.title || "");
    if (!cacheKey) return;
    const cached = state.coverCache[cacheKey];
    if (cached) {
      if (cached !== "none") {
        imgEl.src = cached;
        imgEl.addEventListener("load", () => imgEl.classList.add("loaded"), { once: true });
      }
      return;
    }
    if (state.coverInflight.has(cacheKey) || state.coverInflight.size > 6) return;
    state.coverInflight.add(cacheKey);

    const qTitle = cleanBookTitleForCoverLookup(item.title);
    fetch(`https://openlibrary.org/search.json?title=${encodeURIComponent(qTitle)}&limit=1`)
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        const coverId = data?.docs?.[0]?.cover_i;
        if (coverId) {
          const url = `https://covers.openlibrary.org/b/id/${coverId}-M.jpg`;
          state.coverCache[cacheKey] = url;
          saveJsonStorage(COVER_CACHE_KEY, state.coverCache);
          imgEl.src = url;
          imgEl.addEventListener("load", () => imgEl.classList.add("loaded"), { once: true });
        } else {
          state.coverCache[cacheKey] = "none";
          saveJsonStorage(COVER_CACHE_KEY, state.coverCache);
        }
      })
      .catch(() => {
        // Silent fallback to generative editorial cover
      })
      .finally(() => {
        state.coverInflight.delete(cacheKey);
      });
  }

  function buildBookCover(item) {
    const pal = pickCoverPalette(item);
    const img = el("img", {
      className: "book-cover-img",
      attrs: { alt: `Sampul ${item.title}`, loading: "lazy", decoding: "async" },
    });
    img.addEventListener("error", () => img.classList.remove("loaded"));

    const cover = el(
      "div",
      { className: "book-cover", attrs: { style: `background: ${pal.bg};` } },
      el("span", { className: "book-cover-genre", text: pal.label }),
      el("span", { className: "book-cover-title", text: item.title }),
      img
    );

    upgradeCoverWithOpenLibrary(item, img);
    return cover;
  }

  // ---------- Main Tabs (Accessible + beforematch) ----------

  function initMainTabs() {
    const tabs = $$('.tab-btn[role="tab"]');
    const panels = $$('[role="tabpanel"]');

    function activateTab(tabBtn, focusTab = false) {
      const targetId = tabBtn.dataset.panel;
      for (const t of tabs) {
        const active = t === tabBtn;
        t.setAttribute("aria-selected", active ? "true" : "false");
        t.tabIndex = active ? 0 : -1;
      }
      for (const p of panels) {
        if (p.id === targetId) {
          p.removeAttribute("hidden");
        } else {
          p.setAttribute("hidden", "until-found");
        }
      }
      if (focusTab) tabBtn.focus();
    }

    tabs.forEach((btn, idx) => {
      btn.addEventListener("click", () => activateTab(btn, false));
      btn.addEventListener("keydown", (e) => {
        let nextIdx = null;
        if (e.key === "ArrowRight") nextIdx = (idx + 1) % tabs.length;
        else if (e.key === "ArrowLeft") nextIdx = (idx - 1 + tabs.length) % tabs.length;
        else if (e.key === "Home") nextIdx = 0;
        else if (e.key === "End") nextIdx = tabs.length - 1;
        if (nextIdx !== null) {
          e.preventDefault();
          activateTab(tabs[nextIdx], true);
        }
      });
    });

    panels.forEach((panel) => {
      panel.addEventListener("beforematch", () => {
        const owner = tabs.find((t) => t.dataset.panel === panel.id);
        if (owner) activateTab(owner, false);
      });
    });
  }

  // ---------- Sub-Tabs & Layout Switcher ----------

  function initSubTabs() {
    const demoSubBtns = $$(".subtab-btn[data-subpanel]");
    demoSubBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.subpanel;
        state.subPanel = target;
        demoSubBtns.forEach((b) => {
          const on = b.dataset.subpanel === target;
          b.classList.toggle("active", on);
          b.setAttribute("aria-selected", on ? "true" : "false");
        });
        ["sub-recs", "sub-math", "sub-eval"].forEach((id) => {
          const panel = $("#" + id);
          if (panel) panel.hidden = id !== target;
        });
      });
    });

    const evalSubBtns = $$(".subtab-btn[data-evalsub]");
    evalSubBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.evalsub;
        state.evalSubPanel = target;
        evalSubBtns.forEach((b) => {
          const on = b.dataset.evalsub === target;
          b.classList.toggle("active", on);
          b.setAttribute("aria-selected", on ? "true" : "false");
        });
        ["eval-offline", "eval-hp-summary", "eval-hp-form"].forEach((id) => {
          const panel = $("#" + id);
          if (panel) panel.hidden = id !== target;
        });
      });
    });

    $$("[data-layout]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.layoutMode = btn.dataset.layout;
        $$("[data-layout]").forEach((b) => b.classList.toggle("active", b.dataset.layout === state.layoutMode));
        const list = $("#rec-list");
        if (list) list.classList.toggle("is-grid", state.layoutMode === "grid");
      });
    });
    const list = $("#rec-list");
    if (list) list.classList.toggle("is-grid", state.layoutMode === "grid");
  }

  // ---------- Query Mode, Curated Shelf, Trope Picker & Action Bar ----------

  function syncExecOptions() {
    const sel = $("#exec-mode-select");
    if (!sel) return;
    const opts = EXEC_OPTIONS[state.queryMode] || EXEC_OPTIONS.freetext;
    clearNode(sel);
    for (const o of opts) {
      sel.appendChild(el("option", { text: o.label, attrs: { value: o.value } }));
    }
    if (!opts.some((o) => o.value === state.execMode)) {
      state.execMode = opts[0].value;
    }
    sel.value = state.execMode;
    const devWrap = $("#device-wrap");
    if (devWrap) {
      const needsDevice = state.execMode === "live" || state.execMode === "bart_zeroshot";
      devWrap.style.display = needsDevice ? "flex" : "none";
    }
  }

  function setQueryMode(mode) {
    state.queryMode = mode;
    $$("[data-qmode]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.qmode === mode);
    });
    const panels = {
      freetext: $("#input-freetext"),
      tropes: $("#input-tropes"),
      catalog: $("#input-catalog"),
      sample: $("#input-sample"),
    };
    for (const [k, p] of Object.entries(panels)) {
      if (p) p.hidden = k !== mode;
    }
    syncExecOptions();
  }

  function renderCuratedShelf() {
    const row = $("#curated-shelf-row");
    if (!row) return;
    clearNode(row);
    CURATED_SHELVES.forEach((s) => {
      const tile = el(
        "button",
        { className: "shelf-tile", attrs: { type: "button" } },
        el("span", { className: "shelf-tile-tag", text: s.tag }),
        el("div", { className: "shelf-tile-title", text: s.title }),
        el("div", { className: "shelf-tile-desc", text: s.desc })
      );
      tile.addEventListener("click", () => {
        state.selectedTropes = [...s.tropes];
        renderTropePicker(state.bootstrap?.top_tropes || [], $("#trope-picker-search")?.value || "");
        setQueryMode("tropes");
        fetchRecommend();
      });
      row.appendChild(tile);
    });
  }

  function renderTropePicker(topTropes, filterText = "") {
    const grid = $("#trope-picker-grid");
    const cntEl = $("#selected-tropes-count");
    if (cntEl) cntEl.textContent = `${state.selectedTropes.length} trope dipilih`;
    if (!grid) return;
    clearNode(grid);

    const q = filterText.trim().toLowerCase();
    const list = (topTropes || []).filter((t) => !q || t.tag.toLowerCase().includes(q));
    if (!list.length) {
      grid.appendChild(el("span", { className: "muted", text: "Trope tidak ditemukan." }));
      return;
    }

    list.forEach((t) => {
      const on = state.selectedTropes.includes(t.tag);
      const pill = el(
        "button",
        { className: `trope-pick-pill${on ? " active" : ""}`, attrs: { type: "button" } },
        el("span", { text: `#${t.tag}` }),
        el("span", { className: "trope-pick-count", text: fmtInt(t.count) })
      );
      pill.addEventListener("click", () => {
        if (state.selectedTropes.includes(t.tag)) {
          state.selectedTropes = state.selectedTropes.filter((x) => x !== t.tag);
        } else {
          state.selectedTropes.push(t.tag);
        }
        renderTropePicker(topTropes, $("#trope-picker-search")?.value || "");
      });
      grid.appendChild(pill);
    });
  }

  function renderSelectedBooks() {
    const bar = $("#selected-books-bar");
    if (!bar) return;
    clearNode(bar);
    if (!state.selectedBooks.length) {
      bar.hidden = true;
      return;
    }
    bar.hidden = false;
    for (const book of state.selectedBooks) {
      const removeBtn = el("button", {
        text: "x",
        attrs: { type: "button", "aria-label": `Hapus ${book.title}` },
      });
      removeBtn.addEventListener("click", () => {
        state.selectedBooks = state.selectedBooks.filter((b) => b.catalog_idx !== book.catalog_idx);
        renderSelectedBooks();
        updatePresetCardSelection();
      });
      bar.appendChild(
        el("span", { className: "selected-chip" }, el("span", { text: book.title }), removeBtn)
      );
    }
  }

  function updatePresetCardSelection() {
    const selectedSet = new Set(state.selectedBooks.map((b) => b.catalog_idx));
    $$(".preset-card", $("#preset-grid")).forEach((card) => {
      const idx = Number(card.dataset.catalogIdx);
      card.classList.toggle("selected", selectedSet.has(idx));
    });
  }

  function addCatalogBook(book, replaceIfSingle = false) {
    if (!book || book.catalog_idx === undefined) return;
    if (replaceIfSingle) {
      state.selectedBooks = [book];
    } else if (!state.selectedBooks.some((b) => b.catalog_idx === book.catalog_idx)) {
      state.selectedBooks.push(book);
    }
    renderSelectedBooks();
    updatePresetCardSelection();
  }

  function triggerSimilarSearch(item) {
    if (item.catalog_idx === undefined || item.catalog_idx === null) return;
    addCatalogBook(
      { catalog_idx: item.catalog_idx, title: item.title, n_ratings: item.n_ratings || 0, tags: item.matched_tropes || [] },
      true
    );
    setQueryMode("catalog");
    fetchRecommend();
  }

  function populateInputControls(boot) {
    renderCuratedShelf();
    renderTropePicker(boot.top_tropes || [], "");

    // 1. Free-text presets
    const ftBox = $("#ft-preset-buttons");
    const ftArea = $("#freetext-area");
    if (ftBox && Array.isArray(boot.freetext_presets)) {
      clearNode(ftBox);
      boot.freetext_presets.forEach((p, i) => {
        const syn = p.synopsis || p.text || "";
        const btn = el("button", {
          className: "chip-btn",
          text: p.label,
          attrs: { type: "button" },
        });
        btn.addEventListener("click", () => {
          if (ftArea) ftArea.value = syn;
          setQueryMode("freetext");
          fetchRecommend();
        });
        ftBox.appendChild(btn);
        if (i === 0 && ftArea && !ftArea.value.trim()) {
          ftArea.value = syn;
        }
      });
    }

    // 2. Catalog presets
    const presetGrid = $("#preset-grid");
    if (presetGrid && Array.isArray(boot.demo_presets)) {
      clearNode(presetGrid);
      boot.demo_presets.forEach((p, idx) => {
        const title = p.label || p.title || `Buku #${p.catalog_idx}`;
        const card = el(
          "button",
          {
            className: "preset-card",
            attrs: { type: "button" },
            dataset: { catalogIdx: p.catalog_idx },
          },
          el("div", { className: "preset-title", text: title }),
          el("div", {
            className: "preset-meta",
            text: `${fmtInt(p.n_ratings)} ratings | ${p.theme || p.query_id || "Katalog"}`,
          })
        );
        card.addEventListener("click", () => {
          addCatalogBook(
            { catalog_idx: p.catalog_idx, title, n_ratings: p.n_ratings, tags: [] },
            true
          );
          fetchRecommend();
        });
        presetGrid.appendChild(card);
        if (idx === 0 && state.selectedBooks.length === 0) {
          state.selectedBooks = [{ catalog_idx: p.catalog_idx, title, n_ratings: p.n_ratings, tags: [] }];
        }
      });
      renderSelectedBooks();
      updatePresetCardSelection();
    }

    // 3. Sample queries
    const sampleGrid = $("#sample-grid");
    if (sampleGrid && Array.isArray(boot.sample_queries)) {
      clearNode(sampleGrid);
      boot.sample_queries.forEach((q) => {
        const qid = q.query_id || q.id || "Q1";
        const active = state.selectedSampleQids.includes(qid);
        const cleanSyn = stripHtml(q.synopsis || "");
        const shortSyn = cleanSyn.length > 130 ? cleanSyn.slice(0, 127) + "..." : cleanSyn;
        const card = el(
          "button",
          {
            className: `sample-card${active ? " active" : ""}`,
            attrs: { type: "button" },
            dataset: { qid },
          },
          el("div", { className: "sample-qid", text: `${qid} | ${q.title || "Studi Kasus"}` }),
          el("div", { className: "sample-desc", text: shortSyn || (q.t_q || []).join(", ") })
        );
        card.addEventListener("click", () => {
          if (state.selectedSampleQids.includes(qid)) {
            if (state.selectedSampleQids.length > 1) {
              state.selectedSampleQids = state.selectedSampleQids.filter((id) => id !== qid);
            }
          } else {
            state.selectedSampleQids.push(qid);
          }
          $$(".sample-card", sampleGrid).forEach((c) => {
            c.classList.toggle("active", state.selectedSampleQids.includes(c.dataset.qid));
          });
        });
        sampleGrid.appendChild(card);
      });
    }

    // 4. Device dropdown
    const devSel = $("#device-select");
    if (devSel) {
      clearNode(devSel);
      devSel.appendChild(el("option", { text: boot.has_cuda ? `Auto (${boot.gpu_name || "CUDA"})` : "Auto (CPU)", attrs: { value: "auto" } }));
      devSel.appendChild(el("option", { text: "CPU Only", attrs: { value: "cpu" } }));
      devSel.value = state.device;
    }

    // 5. Tab 2 Latency preset dropdown
    const latSel = $("#lat-preset-select");
    if (latSel && Array.isArray(boot.demo_presets)) {
      clearNode(latSel);
      boot.demo_presets.forEach((p) => {
        const title = p.label || p.title || `Buku #${p.catalog_idx}`;
        latSel.appendChild(
          el("option", { text: `${title} (${fmtInt(p.n_ratings)} ratings)`, attrs: { value: String(p.catalog_idx) } })
        );
      });
    }
  }

  function initInputEvents() {
    $$("[data-qmode]").forEach((btn) => {
      btn.addEventListener("click", () => setQueryMode(btn.dataset.qmode));
    });

    const tropeSearch = $("#trope-picker-search");
    if (tropeSearch) {
      tropeSearch.addEventListener("input", () => {
        renderTropePicker(state.bootstrap?.top_tropes || [], tropeSearch.value);
      });
    }

    const togglePresetsBtn = $("#toggle-presets-btn");
    const presetGrid = $("#preset-grid");
    if (togglePresetsBtn && presetGrid) {
      togglePresetsBtn.addEventListener("click", () => {
        state.presetsOpen = !state.presetsOpen;
        presetGrid.hidden = !state.presetsOpen;
        togglePresetsBtn.textContent = state.presetsOpen ? "Sembunyikan Preset" : "Tampilkan Preset";
      });
    }

    const searchInput = $("#catalog-search-input");
    const searchBtn = $("#catalog-search-btn");
    const resultsBox = $("#catalog-search-results");

    async function doSearch() {
      if (!searchInput || !resultsBox) return;
      const q = searchInput.value.trim();
      if (!q) {
        resultsBox.hidden = true;
        clearNode(resultsBox);
        return;
      }
      try {
        const res = await fetch(`/api/search?q=${encodeURIComponent(q)}&limit=25`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        clearNode(resultsBox);
        const rows = data.results || [];
        if (!rows.length) {
          resultsBox.appendChild(el("div", { className: "search-result-item muted", text: "Tidak ada buku ditemukan." }));
        } else {
          rows.forEach((b) => {
            const item = el(
              "button",
              { className: "search-result-item", attrs: { type: "button" } },
              el("strong", { text: b.title }),
              el("span", { text: `${fmtInt(b.n_ratings)} ratings | ${(b.tags || []).slice(0, 4).join(", ")}` })
            );
            item.addEventListener("click", () => {
              addCatalogBook(b, false);
              resultsBox.hidden = true;
            });
            resultsBox.appendChild(item);
          });
        }
        resultsBox.hidden = false;
      } catch (err) {
        showStatus(`Gagal mencari katalog: ${err.message}`, true);
      }
    }

    if (searchBtn) searchBtn.addEventListener("click", doSearch);
    if (searchInput) {
      searchInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter") {
          e.preventDefault();
          doSearch();
        }
      });
      searchInput.addEventListener("input", () => {
        clearTimeout(state.searchTimer);
        if (!searchInput.value.trim()) {
          if (resultsBox) resultsBox.hidden = true;
          return;
        }
        state.searchTimer = setTimeout(doSearch, 260);
      });
    }

    document.addEventListener("click", (e) => {
      if (resultsBox && !resultsBox.hidden) {
        const wrap = $("#input-catalog");
        if (wrap && !wrap.contains(e.target)) {
          resultsBox.hidden = true;
        }
      }
    });

    const execSel = $("#exec-mode-select");
    if (execSel) {
      execSel.addEventListener("change", () => {
        state.execMode = execSel.value;
        syncExecOptions();
      });
    }

    const devSel = $("#device-select");
    if (devSel) {
      devSel.addEventListener("change", () => {
        state.device = devSel.value;
      });
    }

    const runBtn = $("#run-recommend-btn");
    if (runBtn) {
      runBtn.addEventListener("click", () => fetchRecommend());
    }
  }

  // ---------- Sticky Fusion Bar & Instant Client Re-rank ----------

  function updateFusionReadout() {
    const readout = $("#lambda-readout");
    const splitTag = $("#lambda-split-tag");
    const formulaCap = $("#formula-caption");
    const lam = state.lam;
    if (readout) readout.textContent = `lambda = ${lam.toFixed(2)}`;
    if (splitTag) splitTag.textContent = `${Math.round(lam * 100)}% SBERT / ${Math.round((1 - lam) * 100)}% ATO`;
    if (formulaCap) {
      formulaCap.textContent = `Score(q,d) = ${lam.toFixed(2)} * CosSim(q,d) + ${(1 - lam).toFixed(2)} * ATO(q,d)`;
    }
    const slider = $("#lambda-slider");
    if (slider && Number(slider.value) !== lam) slider.value = String(lam);

    $$(".lam-pill[data-lam]").forEach((btn) => {
      btn.classList.toggle("active", Math.abs(Number(btn.dataset.lam) - lam) < 0.001);
    });
    $$("[data-topk]").forEach((btn) => {
      btn.classList.toggle("active", Number(btn.dataset.topk) === state.topK);
    });
    $$("[data-vmode]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.vmode === state.viewMode);
    });
  }

  function initFusionBar() {
    const slider = $("#lambda-slider");
    if (slider) {
      slider.addEventListener("input", () => {
        state.lam = Number(slider.value);
        updateFusionReadout();
        if (state.lastData) rerankClientSide("slider");
      });
    }

    $$(".lam-pill[data-lam]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.lam = Number(btn.dataset.lam);
        updateFusionReadout();
        if (state.lastData) rerankClientSide("preset");
      });
    });

    $$("[data-topk]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.topK = Number(btn.dataset.topk);
        updateFusionReadout();
        if (state.lastData) rerankClientSide("topk");
      });
    });

    $$("[data-vmode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.viewMode = btn.dataset.vmode;
        updateFusionReadout();
        if (state.lastData) rerankClientSide("viewmode");
      });
    });

    updateFusionReadout();
  }

  // ---------- Normalize & Pack Pool ----------

  function normalizePool(rawPool) {
    const list = rawPool || [];
    if (!list.length) return [];
    const scores = list.map((it) => Number(it.sbert_score ?? 0));
    const minS = Math.min(...scores);
    const maxS = Math.max(...scores);
    const span = maxS - minS;

    return list.map((it) => {
      const sRaw = Number(it.sbert_score ?? 0);
      const sNorm = span > 1e-9 ? (sRaw - minS) / span : 1.0;
      const ato = Number(it.ato_score ?? 0);
      const nMatched = Number(it.n_matched ?? 0);
      const nQT = Number(it.n_query_tags ?? 0);
      const overlap = nQT > 0 ? nMatched / nQT : 0;
      const matched = it.matched_tags || [];
      const extra = it.extra_candidate_tags || [];
      const expl = matched.length
        ? `Cocok pada ${nMatched}/${nQT} trope kueri (${matched.slice(0, 4).join(", ")}).`
        : "Kedekatan berbasis kemiripan semantik sinopsis (SBERT).";

      return {
        ...it,
        sbert_raw: sRaw,
        sbert_norm: sNorm,
        ato_score: ato,
        n_shared: nMatched,
        n_q_tropes: nQT,
        overlap_ratio: overlap,
        matched_tropes: matched,
        extra_tropes: extra,
        explanation: expl,
      };
    });
  }

  // ---------- Animated Loading Progress & Skeletons ----------

  let progressInterval = null;

  function renderSkeletonCards(count = 4) {
    const list = $("#rec-list");
    if (!list || state.viewMode === "split") return;
    clearNode(list);
    for (let i = 0; i < count; i++) {
      list.appendChild(
        el(
          "div",
          { className: "skeleton-card", attrs: { "aria-hidden": "true" } },
          el("div", { className: "skel-box skel-cover" }),
          el("div", { className: "skel-box skel-line" }),
          el("div", { className: "skel-box skel-line short" })
        )
      );
    }
  }

  function startLoadingProgress(execMode) {
    const bar = $("#loading-progress-bar");
    const lbl = $("#progress-stage-label");
    const timerEl = $("#progress-elapsed");
    const steps = $$(".p-step");
    if (!bar) return;

    const stageLabels = [
      "Menyiapkan kueri dan perangkat...",
      `Mengekstrak trope (Stage 1A: ${execMode})...`,
      "Menghitung kemiripan semantik SBERT (Stage 1B)...",
      "Menggabungkan skor ATO + SBERT (Stage 2)...",
    ];
    const started = performance.now();
    let stageIdx = 0;
    bar.hidden = false;
    showStatus("");

    const applyStage = (idx) => {
      if (lbl) lbl.textContent = stageLabels[idx] || stageLabels[0];
      steps.forEach((s, si) => {
        s.classList.toggle("done", si < idx);
        s.classList.toggle("active", si === idx);
      });
    };

    applyStage(0);
    if (timerEl) timerEl.textContent = "0.0s";
    renderSkeletonCards(4);

    clearInterval(progressInterval);
    progressInterval = setInterval(() => {
      const elapsed = (performance.now() - started) / 1000;
      if (timerEl) timerEl.textContent = `${elapsed.toFixed(1)}s`;
      const nextStage = elapsed < 0.25 ? 0 : elapsed < 0.7 ? 1 : elapsed < 1.3 ? 2 : 3;
      if (nextStage !== stageIdx) {
        stageIdx = nextStage;
        applyStage(stageIdx);
      }
    }, 100);
  }

  function stopLoadingProgress() {
    clearInterval(progressInterval);
    progressInterval = null;
    const bar = $("#loading-progress-bar");
    if (bar) bar.hidden = true;
    $$(".p-step").forEach((s) => s.classList.remove("active", "done"));
  }

  // ---------- Realtime PC Hardware Specs ----------

  function renderHardwareSpecs(hw) {
    if (!hw) return;
    const noteEl = $("#hw-backend-note");
    const kpiEl = $("#hw-specs-kpis");
    if (noteEl) noteEl.textContent = hw.backend_note || "";

    const gpuSummary = (hw.gpus || []).length
      ? hw.gpus.map((g) => `${g.name}${g.vram_gb ? ` (${g.vram_gb} GB)` : ""}`).join(" | ")
      : "Tidak terdeteksi";
    const ramText = hw.ram_total_gb
      ? `${hw.ram_free_gb ?? "-"} GB bebas / ${hw.ram_total_gb} GB (${hw.ram_used_pct ?? "-"}% terpakai)`
      : "-";

    if (kpiEl) {
      clearNode(kpiEl);
      [
        { label: "CPU", val: `${hw.cpu_name || "-"} (${hw.cpu_threads || "-"} threads)` },
        { label: "RAM (Live)", val: ramText },
        { label: "GPU Terdeteksi", val: gpuSummary },
        { label: "Backend PyTorch", val: `${hw.pytorch_backend || "CPU"} (v${hw.pytorch_version || "-"})` },
      ].forEach((k) => {
        kpiEl.appendChild(
          el("div", { className: "kpi-card" }, el("span", { className: "kpi-label", text: k.label }), el("span", { className: "kpi-val", text: k.val }))
        );
      });
    }

    const latRadios = $("#lat-device-radios");
    if (latRadios && hw.has_cuda && !$('input[name="lat-dev"][value="cuda"]', latRadios)) {
      latRadios.appendChild(
        el(
          "label",
          { className: "radio-option" },
          el("input", { attrs: { type: "radio", name: "lat-dev", value: "cuda" } }),
          el("span", { text: "CUDA (GPU)" })
        )
      );
    }

    const hdrMeta = $("#header-meta");
    if (hdrMeta && state.bootstrap) {
      const boot = state.bootstrap;
      const primaryGpu = (hw.gpus || [])[0]?.name || (hw.has_cuda ? "CUDA" : "CPU");
      const ramBadge = hw.ram_total_gb ? `${Math.round(hw.ram_total_gb)} GB RAM` : "";
      hdrMeta.textContent = `${fmtInt(boot.catalog_size)} buku | ${fmtInt(boot.vocab_size)} tropes | ${primaryGpu}${ramBadge ? ` | ${ramBadge}` : ""}`;
    }
  }

  function initHardwareRefresh() {
    const btn = $("#refresh-hw-btn");
    if (!btn) return;
    btn.addEventListener("click", async () => {
      btn.disabled = true;
      btn.textContent = "Membaca...";
      try {
        const res = await fetch("/api/hardware");
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const hw = await res.json();
        renderHardwareSpecs(hw);
      } catch (err) {
        showStatus(`Gagal membaca spek perangkat: ${err.message}`, true);
      } finally {
        btn.disabled = false;
        btn.textContent = "Refresh Spek Live";
      }
    });
  }

  // ---------- API: /api/recommend ----------

  async function fetchRecommend() {
    if (state.isLoading) return;
    const payload = {
      query_mode: state.queryMode,
      catalog_idxs: state.selectedBooks.map((b) => b.catalog_idx),
      synopsis: ($("#freetext-area")?.value || "").trim(),
      sample_qids: state.selectedSampleQids,
      tropes: state.selectedTropes,
      exec_mode: state.execMode,
      device: state.device,
      lam: state.lam,
      top_k: state.topK,
    };

    if (payload.query_mode === "freetext" && !payload.synopsis) {
      showStatus("Tulis sinopsis atau pilih salah satu contoh cepat terlebih dahulu.", true);
      return;
    }
    if (payload.query_mode === "tropes" && !payload.tropes.length) {
      showStatus("Pilih minimal 1 trope pada panel Racik Trope.", true);
      return;
    }
    if (payload.query_mode === "catalog" && !payload.catalog_idxs.length) {
      showStatus("Pilih minimal 1 buku dari katalog atau preset.", true);
      return;
    }

    state.isLoading = true;
    const runBtn = $("#run-recommend-btn");
    if (runBtn) {
      runBtn.disabled = true;
      runBtn.textContent = "Memproses...";
    }
    startLoadingProgress(payload.exec_mode);

    try {
      const res = await fetch("/api/recommend", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || `HTTP ${res.status}`);
      }
      const raw = await res.json();
      const data = {
        ...raw,
        pool: normalizePool(raw.pool),
      };
      state.lastData = data;
      state.activeTropeFilter = null;
      state.poolById.clear();
      for (const item of data.pool) {
        state.poolById.set(item.catalog_idx, item);
      }
      showStatus("");
      renderFullRecommendResponse(data);
    } catch (err) {
      showStatus(`Gagal mengambil rekomendasi: ${err.message}`, true);
    } finally {
      stopLoadingProgress();
      state.isLoading = false;
      if (runBtn) {
        runBtn.disabled = false;
        runBtn.textContent = "Cari Rekomendasi";
      }
    }
  }

  // ---------- Render Query Summary + Sub-panels ----------

  function renderFullRecommendResponse(data) {
    renderQuerySummary(data);
    rerankClientSide("fresh");
    renderLiveEvalTable(data);
  }

  function renderQuerySummary(data) {
    const q = data.query || {};
    const cfg = data.config || {};
    const t = data.timings_ms || {};

    const metaEl = $("#query-meta");
    if (metaEl) {
      metaEl.textContent = `${cfg.mode || state.execMode} | ${q.tag_source || "trope-extraction"} | Pool ${fmtInt((data.pool || []).length)} kandidat`;
    }
    const titleEl = $("#query-title");
    if (titleEl) titleEl.textContent = q.title || "Query Sinopsis";

    const telTotal = $("#tel-total");
    if (telTotal) telTotal.textContent = `${fmt(t.total_ms, 1)} ms`;

    const telDetail = $("#tel-detail");
    if (telDetail) {
      telDetail.textContent = `Stage1A (ATO) ${fmt(t.stage1a_ms, 1)} ms | Stage1B (SBERT) ${fmt(t.stage1b_ms, 1)} ms | Stage2 (Fusion) ${fmt(t.stage2_ms, 1)} ms`;
    }

    const fullDesc = stripHtml(q.description || "");
    const shortDesc = fullDesc.length > 260 ? fullDesc.slice(0, 257) + "..." : fullDesc;
    const descEl = $("#query-desc");
    if (descEl) descEl.textContent = shortDesc || "Sinopsis tidak tersedia.";

    const moreDet = $("#query-more-details");
    const fullBody = $("#query-full-body");
    if (moreDet && fullBody) {
      if (fullDesc.length > 260) {
        moreDet.hidden = false;
        fullBody.textContent = fullDesc;
      } else {
        moreDet.hidden = true;
        fullBody.textContent = "";
      }
    }

    renderQueryTropes(q.tags || []);
  }

  function renderQueryTropes(tropes) {
    const row = $("#query-tropes-row");
    const clearBtn = $("#clear-trope-filter");
    if (!row) return;
    clearNode(row);
    if (clearBtn) {
      clearBtn.hidden = !state.activeTropeFilter;
      clearBtn.onclick = () => {
        state.activeTropeFilter = null;
        renderQueryTropes(tropes);
        rerankClientSide("filter");
      };
    }
    if (!tropes.length) {
      row.appendChild(el("span", { className: "muted", text: "Tidak ada trope aktif." }));
      return;
    }
    tropes.forEach((tr) => {
      const btn = el("button", {
        className: `trope-pill${state.activeTropeFilter === tr ? " active" : ""}`,
        text: `#${tr}`,
        attrs: { type: "button", title: `Filter hasil yang mengandung #${tr}` },
      });
      btn.addEventListener("click", () => {
        state.activeTropeFilter = state.activeTropeFilter === tr ? null : tr;
        renderQueryTropes(tropes);
        rerankClientSide("filter");
      });
      row.appendChild(btn);
    });
  }

  function computeScoredPool(pool, lam) {
    return (pool || []).map((item) => {
      const sbert = Number(item.sbert_norm ?? 0);
      const ato = Number(item.ato_score ?? 0);
      const hybrid = lam * sbert + (1 - lam) * ato;
      return { ...item, _hybrid: hybrid };
    });
  }

  function rerankClientSide(reason = "slider") {
    const data = state.lastData;
    if (!data) return;

    const scored = computeScoredPool(data.pool, state.lam);
    const filtered = state.activeTropeFilter
      ? scored.filter((it) => (it.matched_tropes || []).includes(state.activeTropeFilter))
      : scored;

    const hybridSorted = [...filtered].sort((a, b) => b._hybrid - a._hybrid || b.sbert_raw - a.sbert_raw);
    const topHybrid = hybridSorted.slice(0, state.topK);
    const sbertTop = [...filtered].sort((a, b) => b.sbert_raw - a.sbert_raw).slice(0, state.topK);

    const singleList = $("#rec-list");
    const splitView = $("#split-view");
    const statusEl = $("#reorder-status");

    if (statusEl) {
      const filterNote = state.activeTropeFilter ? ` | Filter: #${state.activeTropeFilter}` : "";
      statusEl.textContent = `Top-${topHybrid.length} dari ${filtered.length} kandidat${filterNote}`;
    }

    if (state.viewMode === "split") {
      if (singleList) singleList.hidden = true;
      if (splitView) splitView.hidden = false;
      renderSplitLists(sbertTop, topHybrid);
    } else {
      if (splitView) splitView.hidden = true;
      if (singleList) singleList.hidden = false;
      renderSingleRecListWithTransition(singleList, topHybrid, reason);
    }

    renderMathBreakdown(topHybrid, sbertTop);
    syncShelfBadges();
  }

  function buildOrUpdateCard(item, rank) {
    let card = state.cardNodes.get(item.catalog_idx);
    const pct = Math.max(0, Math.min(100, item._hybrid * 100));
    const sbertPct = Math.max(0, Math.min(100, Number(item.sbert_norm || 0) * 100));
    const atoPct = Math.max(0, Math.min(100, Number(item.ato_score || 0) * 100));

    if (!card) {
      const coverEl = buildBookCover(item);

      const titleBtn = el("button", {
        className: "rec-title-btn",
        text: item.title,
        attrs: { type: "button" },
      });
      titleBtn.addEventListener("click", (e) => openBookModal(item, e.currentTarget));

      const detailBtn = el("button", {
        className: "btn-ghost btn-sm",
        text: "Detail",
        attrs: { type: "button" },
      });
      detailBtn.addEventListener("click", (e) => openBookModal(item, e.currentTarget));

      const bookmarkBtn = el("button", {
        className: `bookmark-btn${isBookSaved(item.book_id) ? " saved" : ""}`,
        text: isBookSaved(item.book_id) ? "Tersimpan" : "+ Simpan",
        attrs: { type: "button" },
        dataset: { bid: item.book_id },
      });
      bookmarkBtn.addEventListener("click", () => toggleBookShelf(item));

      const rankBadge = el("span", { className: "rank-badge", text: `#${rank}` });
      const scoreChip = el("span", { className: "score-chip", text: fmt(item._hybrid, 3) });
      const matchPct = el("span", { className: "match-pct-pill", text: `${Math.round(pct)}% Cocok` });
      const popBadge =
        Number(item.n_ratings || 0) >= 10000
          ? el("span", { className: "pop-badge is-popular", text: "Populer" })
          : Number(item.n_ratings || 0) < 500
            ? el("span", { className: "pop-badge is-gem", text: "Hidden Gem" })
            : null;

      const metaEl = el("div", { className: "rec-meta" });
      const barSbert = el("div", { className: "bar-sbert" });
      const barAto = el("div", { className: "bar-ato" });
      const barFill = el("div", { className: "bar-fill" }, barSbert, barAto);
      const breakdown = el("div", { className: "rec-breakdown" });
      const chipsWrap = el("div", { className: "rec-chips" });
      const explEl = el("p", { className: "rec-expl" });

      const bodyWrap = el(
        "div",
        { className: "rec-card-body" },
        el(
          "div",
          { className: "rec-head" },
          el("div", { className: "rec-title-wrap" }, rankBadge, titleBtn),
          el("div", { className: "rec-actions" }, scoreChip, bookmarkBtn, detailBtn)
        ),
        el("div", { className: "rec-badges-inline" }, matchPct, popBadge),
        metaEl,
        el("div", { className: "score-bar" }, barFill),
        breakdown,
        chipsWrap,
        explEl
      );

      card = el(
        "article",
        {
          className: "rec-card",
          dataset: { cid: item.catalog_idx },
          attrs: { style: `view-transition-name: rec-card-${item.catalog_idx};` },
        },
        coverEl,
        bodyWrap
      );

      card._refs = {
        rankBadge,
        scoreChip,
        matchPct,
        metaEl,
        barSbert,
        barAto,
        breakdown,
        chipsWrap,
        explEl,
        lastMatchKey: "",
      };
      state.cardNodes.set(item.catalog_idx, card);
    }

    const r = card._refs;
    r.rankBadge.textContent = `#${rank}`;
    r.scoreChip.textContent = fmt(item._hybrid, 3);
    r.matchPct.textContent = `${Math.round(pct)}% Cocok`;
    r.metaEl.textContent = `Ratings: ${fmtInt(item.n_ratings)} | SBERT raw: ${fmt(item.sbert_raw, 3)} | Shared: ${item.n_shared}/${item.n_q_tropes}`;

    const totalBar = sbertPct * state.lam + atoPct * (1 - state.lam);
    const sShare = totalBar > 0 ? (sbertPct * state.lam) / totalBar : 0.5;
    r.barSbert.style.width = `${(pct * sShare).toFixed(1)}%`;
    r.barAto.style.width = `${(pct * (1 - sShare)).toFixed(1)}%`;

    r.breakdown.textContent = `SBERT norm ${fmt(item.sbert_norm, 3)} (x${state.lam.toFixed(2)}) | ATO ${fmt(item.ato_score, 3)} (x${(1 - state.lam).toFixed(2)}) | Overlap ${fmt(item.overlap_ratio, 2)}`;

    const matchKey = `${(item.matched_tropes || []).join(",")}|${(item.extra_tropes || []).join(",")}`;
    if (r.lastMatchKey !== matchKey) {
      r.lastMatchKey = matchKey;
      clearNode(r.chipsWrap);
      (item.matched_tropes || []).slice(0, 5).forEach((t) => {
        r.chipsWrap.appendChild(el("span", { className: "badge badge-match", text: `#${t}` }));
      });
      (item.extra_tropes || []).slice(0, 3).forEach((t) => {
        r.chipsWrap.appendChild(el("span", { className: "badge badge-extra", text: `+${t}` }));
      });
    }

    r.explEl.textContent = item.explanation || "";
    return card;
  }

  function renderSingleRecListWithTransition(container, items, reason) {
    if (!container) return;
    if (!items.length) {
      clearNode(container);
      container.appendChild(el("div", { className: "empty-state", text: "Tidak ada kandidat yang cocok dengan filter aktif." }));
      return;
    }

    const applyDomOrder = () => {
      const canMoveBefore = typeof container.moveBefore === "function";
      const targetNodes = items.map((it, idx) => buildOrUpdateCard(it, idx + 1));
      const targetSet = new Set(targetNodes);

      for (const child of Array.from(container.children)) {
        if (!targetSet.has(child)) child.remove();
      }

      for (const node of targetNodes) {
        if (canMoveBefore && node.parentNode === container) {
          container.moveBefore(node, null);
        } else {
          container.appendChild(node);
        }
      }
    };

    const allowTransition =
      reason !== "fresh" &&
      typeof document.startViewTransition === "function" &&
      !window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    if (allowTransition) {
      try {
        const vt = document.startViewTransition(() => applyDomOrder());
        vt.ready?.catch(() => {});
        vt.finished?.catch(() => {});
      } catch {
        applyDomOrder();
      }
    } else {
      applyDomOrder();
    }
  }

  function renderSplitLists(sbertTop, hybridTop) {
    const leftBox = $("#split-sbert-list");
    const rightBox = $("#split-hybrid-list");
    const rightHeading = $("#split-hybrid-heading");
    if (rightHeading) {
      rightHeading.textContent = `Hybrid Reranked (lambda = ${state.lam.toFixed(2)})`;
    }

    function fillCompactList(box, items, isSbert) {
      if (!box) return;
      clearNode(box);
      items.forEach((it, i) => {
        const btn = el("button", {
          className: "rec-title-btn",
          text: `#${i + 1} ${it.title}`,
          attrs: { type: "button" },
        });
        btn.addEventListener("click", (e) => openBookModal(it, e.currentTarget));
        const val = isSbert ? fmt(it.sbert_raw, 3) : fmt(it._hybrid, 3);
        const card = el(
          "div",
          { className: "split-item" },
          el("div", { className: "split-item-head" }, btn, el("span", { className: "score-chip", text: val })),
          el("div", {
            className: "split-item-meta",
            text: `SBERT: ${fmt(it.sbert_raw, 3)} | ATO: ${fmt(it.ato_score, 3)} | Shared: ${it.n_shared}/${it.n_q_tropes}`,
          })
        );
        box.appendChild(card);
      });
    }

    fillCompactList(leftBox, sbertTop, true);
    fillCompactList(rightBox, hybridTop, false);
  }

  // ---------- Sub-panel 2: Bedah Perhitungan ----------

  function renderMathBreakdown(topHybrid, sbertTop) {
    const casesGrid = $("#cases-grid");
    if (casesGrid) {
      clearNode(casesGrid);
      const sortedByAto = [...topHybrid].sort((a, b) => b.ato_score - a.ato_score);
      const rescued = topHybrid.find((it) => (it.rank_sbert || 99) > 10 && it.ato_score >= 0.4) || sortedByAto[0];
      const top1 = topHybrid[0];
      const trap = sbertTop.find((it) => it.ato_score < 0.25 && (it.rank_sbert || 99) <= 5) || sbertTop[0];

      const cards = [
        { label: "Top-1 Hybrid", item: top1, note: top1 ? `Skor gabungan tertinggi (${fmt(top1._hybrid, 3)})` : "-" },
        { label: "Diselamatkan ATO", item: rescued, note: rescued ? `Rank SBERT #${rescued.rank_sbert || "-"} dengan ATO ${fmt(rescued.ato_score, 3)}` : "-" },
        { label: "SBERT Trap (ATO Rendah)", item: trap, note: trap ? `SBERT tinggi (${fmt(trap.sbert_raw, 3)}) tapi ATO ${fmt(trap.ato_score, 3)}` : "-" },
      ];

      cards.forEach((c) => {
        const card = el(
          "div",
          { className: "case-card" },
          el("span", { className: "case-tag", text: c.label }),
          el("div", { className: "case-title", text: c.item ? c.item.title : "-" }),
          el("div", { className: "case-desc", text: c.note })
        );
        casesGrid.appendChild(card);
      });
    }

    const tbody = $("#math-table-body");
    if (tbody) {
      clearNode(tbody);
      const cols = [
        "Rank", "Judul", "SBERT Raw", "SBERT Norm", "ATO", "Overlap",
        "H_bar", "H_max", "Hybrid", "Shared", "Matched Tropes",
      ];
      topHybrid.forEach((it, idx) => {
        const hBar = state.lam * it.sbert_norm + (1 - state.lam) * it.ato_score;
        const hMax = Math.max(it.sbert_norm, it.ato_score);
        const vals = [
          `#${idx + 1}`,
          it.title,
          fmt(it.sbert_raw, 3),
          fmt(it.sbert_norm, 3),
          fmt(it.ato_score, 3),
          fmt(it.overlap_ratio, 3),
          fmt(hBar, 3),
          fmt(hMax, 3),
          fmt(it._hybrid, 3),
          `${it.n_shared}/${it.n_q_tropes}`,
          (it.matched_tropes || []).join(", ") || "-",
        ];
        const tr = el("tr");
        vals.forEach((v, ci) => {
          tr.appendChild(
            el("td", {
              className: ci === 0 || (ci >= 2 && ci <= 9) ? "num" : "",
              text: v,
              attrs: { "data-label": cols[ci] },
            })
          );
        });
        tbody.appendChild(tr);
      });
    }

    const baseBody = $("#sbert-baseline-body");
    if (baseBody) {
      clearNode(baseBody);
      const baseCols = ["Rank SBERT", "Judul", "SBERT Raw", "ATO", "Matched Tropes"];
      sbertTop.forEach((it, idx) => {
        const vals = [
          `#${idx + 1}`,
          it.title,
          fmt(it.sbert_raw, 3),
          fmt(it.ato_score, 3),
          (it.matched_tropes || []).join(", ") || "-",
        ];
        const tr = el("tr");
        vals.forEach((v, ci) => {
          tr.appendChild(
            el("td", {
              className: ci === 0 || ci === 2 || ci === 3 ? "num" : "",
              text: v,
              attrs: { "data-label": baseCols[ci] },
            })
          );
        });
        baseBody.appendChild(tr);
      });
    }
  }

  function initMathControls() {
    const baseBtn = $("#toggle-sbert-baseline-btn");
    const baseWrap = $("#sbert-baseline-wrap");
    if (baseBtn && baseWrap) {
      baseBtn.addEventListener("click", () => {
        state.showSbertBaseline = !state.showSbertBaseline;
        baseWrap.hidden = !state.showSbertBaseline;
        baseBtn.textContent = state.showSbertBaseline ? "Sembunyikan Baseline" : "Tampilkan Baseline";
      });
    }
  }

  // ---------- Sub-panel 3: Evaluasi Kueri ----------

  function computeLiveEvalMetrics(items, thr, k, totalRelevant, useOrig) {
    const top = items.slice(0, k);
    let hits = 0;
    let dcg = 0;
    let rr = 0;
    top.forEach((it, i) => {
      const cnt = useOrig ? Number(it.orig_shared_count || 0) : Number(it.n_shared || 0);
      const rel = cnt >= thr ? 1 : 0;
      if (rel) {
        hits += 1;
        dcg += 1 / Math.log2(i + 2);
        if (rr === 0) rr = 1 / (i + 1);
      }
    });
    const idealHits = Math.min(k, totalRelevant > 0 ? totalRelevant : hits);
    let idcg = 0;
    for (let i = 0; i < idealHits; i++) idcg += 1 / Math.log2(i + 2);
    return {
      prec: top.length ? hits / top.length : 0,
      rec: totalRelevant > 0 ? hits / totalRelevant : 0,
      ndcg: idcg > 0 ? dcg / idcg : 0,
      mrr: rr,
      hits,
    };
  }

  function renderLiveEvalTable(data) {
    const noteEl = $("#live-eval-note");
    const headEl = $("#live-eval-head");
    const bodyEl = $("#live-eval-body");
    if (!headEl || !bodyEl) return;

    const meta = (data && data.eval_meta) || {};
    const thr = state.minShared;
    const useOrig = Boolean(meta.ground_truth_available);
    const corpusRel = Number((meta.corpus_rel_by_thr || {})[String(thr)] || 0);
    if (noteEl) {
      noteEl.textContent = useOrig
        ? `Threshold relevansi: minimal ${thr} shared original tropes (total relevan di korpus: ${fmtInt(corpusRel)} buku).`
        : `Mode ${meta.kind || "freetext"}: relevansi dihitung dari jumlah matched tropes >= ${thr} dalam pool kandidat.`;
    }

    const pool = computeScoredPool(data.pool || [], state.lam);
    const sbertRanked = [...pool].sort((a, b) => b.sbert_raw - a.sbert_raw);
    const atoRanked = [...pool].sort((a, b) => b.ato_score - a.ato_score);
    const hybridRanked = [...pool].sort((a, b) => b._hybrid - a._hybrid);

    const kList = [5, 10];
    const headers = ["Model", "P@5", "R@5", "nDCG@5", "P@10", "R@10", "nDCG@10", "MRR@10"];
    clearNode(headEl);
    const trH = el("tr");
    headers.forEach((h) => trH.appendChild(el("th", { text: h })));
    headEl.appendChild(trH);

    const rows = [
      { name: "SBERT Baseline (lambda=1.0)", list: sbertRanked },
      { name: "ATO Only (lambda=0.0)", list: atoRanked },
      { name: `Hybrid (lambda=${state.lam.toFixed(2)})`, list: hybridRanked },
    ];

    clearNode(bodyEl);
    rows.forEach((r) => {
      const fallbackRel = r.list.filter((x) => (useOrig ? x.orig_shared_count : x.n_shared) >= thr).length;
      const totRel = corpusRel || fallbackRel;
      const m5 = computeLiveEvalMetrics(r.list, thr, kList[0], totRel, useOrig);
      const m10 = computeLiveEvalMetrics(r.list, thr, kList[1], totRel, useOrig);
      const vals = [
        r.name,
        fmt(m5.prec, 3),
        fmt(m5.rec, 3),
        fmt(m5.ndcg, 3),
        fmt(m10.prec, 3),
        fmt(m10.rec, 3),
        fmt(m10.ndcg, 3),
        fmt(m10.mrr, 3),
      ];
      const tr = el("tr");
      vals.forEach((v, ci) => {
        tr.appendChild(
          el("td", {
            className: ci > 0 ? "num" : "",
            text: v,
            attrs: { "data-label": headers[ci] },
          })
        );
      });
      bodyEl.appendChild(tr);
    });
  }

  function initLiveEvalSlider() {
    const sl = $("#min-shared-slider");
    const valEl = $("#min-shared-val");
    if (!sl) return;
    sl.addEventListener("input", () => {
      state.minShared = Number(sl.value);
      if (valEl) valEl.textContent = String(state.minShared);
      if (state.lastData) renderLiveEvalTable(state.lastData);
    });
  }

  // ---------- Native <dialog> Book Modal ----------

  function openBookModal(item, triggerEl) {
    const dlg = $("#book-modal");
    if (!dlg) return;
    state.lastModalTrigger = triggerEl || document.activeElement;
    state.activeModalItem = item;

    const meta = $("#book-modal-meta");
    const title = $("#book-modal-title");
    const body = $("#book-modal-body");
    const simBtn = $("#modal-find-similar-btn");
    const grLink = $("#modal-goodreads-link");

    if (meta) meta.textContent = `Ratings: ${fmtInt(item.n_ratings)} | SBERT: ${fmt(item.sbert_raw, 4)} | ATO: ${fmt(item.ato_score, 4)}`;
    if (title) title.textContent = item.title || "Detail Buku";
    if (body) {
      clearNode(body);
      body.appendChild(el("p", { text: stripHtml(item.description) || "Deskripsi lengkap tidak tersedia." }));
      if ((item.matched_tropes || []).length) {
        body.appendChild(el("h4", { text: "Trope yang Sama (Cocok dengan Kueri)" }));
        const wrap = el("div", { className: "rec-chips" });
        item.matched_tropes.forEach((t) => wrap.appendChild(el("span", { className: "badge badge-match", text: `#${t}` })));
        body.appendChild(wrap);
      }
      if ((item.extra_tropes || []).length) {
        body.appendChild(el("h4", { text: "Nuansa Tambahan di Buku Ini" }));
        const wrap2 = el("div", { className: "rec-chips" });
        item.extra_tropes.slice(0, 16).forEach((t) => wrap2.appendChild(el("span", { className: "badge badge-extra", text: `+${t}` })));
        body.appendChild(wrap2);
      }
    }

    if (simBtn) {
      const canSim = item.catalog_idx !== undefined && item.catalog_idx !== null && state.lastData?.eval_meta?.kind !== "sample";
      simBtn.hidden = !canSim;
      simBtn.onclick = () => {
        dlg.close();
        triggerSimilarSearch(item);
      };
    }

    if (grLink) {
      if (item.book_id) {
        grLink.hidden = false;
        grLink.href = `https://www.goodreads.com/book/show/${encodeURIComponent(item.book_id)}`;
      } else {
        grLink.hidden = true;
      }
    }

    syncShelfBadges();

    if (typeof dlg.showModal === "function") {
      dlg.showModal();
    } else {
      dlg.setAttribute("open", "");
    }
  }

  function initModal() {
    const dlg = $("#book-modal");
    const bmBtn = $("#modal-bookmark-btn");
    if (bmBtn) {
      bmBtn.addEventListener("click", () => {
        if (state.activeModalItem) toggleBookShelf(state.activeModalItem);
      });
    }
    if (!dlg) return;
    dlg.addEventListener("click", (e) => {
      if (e.target === dlg) dlg.close("backdrop");
    });
    dlg.addEventListener("close", () => {
      if (state.lastModalTrigger && typeof state.lastModalTrigger.focus === "function") {
        state.lastModalTrigger.focus();
      }
    });
  }

  // ---------- Tab 2: Benchmark & Latency ----------

  function renderLatencySection(lat) {
    const metaEl = $("#bench-lat-meta");
    const headEl = $("#latency-summary-head");
    const bodyEl = $("#latency-summary-body");
    if (!lat || !headEl || !bodyEl) return;

    const modes = lat.modes || [];
    if (metaEl) metaEl.textContent = `${modes.length} skenario benchmark tersimpan`;

    const cols = ["Skenario", "Device", "Mean (ms)", "Median (ms)", "Min (ms)", "Max (ms)", "Speedup"];
    clearNode(headEl);
    const trH = el("tr");
    cols.forEach((c) => trH.appendChild(el("th", { text: c })));
    headEl.appendChild(trH);

    clearNode(bodyEl);
    modes.forEach((row) => {
      const vals = [
        row.label || row.key || "-",
        row.device || "-",
        fmt(row.mean_total_ms, 2),
        fmt(row.median_total_ms, 2),
        fmt(row.min_total_ms, 2),
        fmt(row.max_total_ms, 2),
        `${fmt(row.speedup_vs_cpu_live, 1)}x`,
      ];
      const tr = el("tr");
      vals.forEach((v, ci) => {
        tr.appendChild(
          el("td", {
            className: ci >= 2 ? "num" : "",
            text: v,
            attrs: { "data-label": cols[ci] },
          })
        );
      });
      bodyEl.appendChild(tr);
    });

    renderLatencySvgChart(modes);
  }

  function renderLatencySvgChart(modes) {
    const box = $("#latency-chart-box");
    if (!box) return;
    clearNode(box);
    if (!modes.length) {
      box.appendChild(el("div", { className: "empty-state", text: "Data benchmark latensi belum tersedia." }));
      return;
    }

    const w = 760;
    const h = 240;
    const padL = 250;
    const padR = 95;
    const padT = 18;
    const padB = 26;
    const innerW = w - padL - padR;
    const innerH = h - padT - padB;
    const rowH = innerH / modes.length;

    const vals = modes.map((r) => Number(r.mean_total_ms || 0));
    const maxVal = Math.max(...vals, 1);
    const scaleX = (v) => {
      if (state.latencyLogScale) {
        return (Math.log10(Math.max(v, 0.1) + 1) / Math.log10(maxVal + 1)) * innerW;
      }
      return (v / maxVal) * innerW;
    };

    const svg = svgEl("svg", {
      viewBox: `0 0 ${w} ${h}`,
      className: "svg-chart",
      role: "img",
      "aria-label": "Grafik perbandingan mean latency skenario",
    });

    modes.forEach((row, i) => {
      const y = padT + i * rowH + rowH * 0.18;
      const barH = Math.max(14, rowH * 0.62);
      const val = Number(row.mean_total_ms || 0);
      const bw = Math.max(4, scaleX(val));
      const color = val < 25 ? "#10b981" : val < 200 ? "#6366f1" : "#f59e0b";

      const lbl = svgEl("text", {
        x: padL - 10,
        y: y + barH * 0.68,
        "text-anchor": "end",
        className: "svg-label",
      });
      lbl.textContent = (row.label || row.key || "").slice(0, 32);

      const rect = svgEl("rect", {
        x: padL,
        y,
        width: bw,
        height: barH,
        rx: 4,
        fill: color,
      });

      const valTxt = svgEl("text", {
        x: padL + bw + 8,
        y: y + barH * 0.68,
        className: "svg-val",
      });
      valTxt.textContent = `${fmt(val, 2)} ms`;

      svg.appendChild(lbl);
      svg.appendChild(rect);
      svg.appendChild(valTxt);
    });

    box.appendChild(svg);
  }

  function initLatencyRunner() {
    const logToggle = $("#lat-log-toggle");
    if (logToggle) {
      logToggle.addEventListener("change", () => {
        state.latencyLogScale = logToggle.checked;
        if (state.bootstrap?.latency) renderLatencySvgChart(state.bootstrap.latency.modes || []);
      });
    }

    const btn = $("#run-lat-test-btn");
    if (!btn) return;
    btn.addEventListener("click", async () => {
      const catIdx = Number($("#lat-preset-select")?.value || 0);
      const dev = $('input[name="lat-dev"]:checked')?.value || "auto";
      const status = $("#lat-test-status");
      const resBox = $("#lat-test-results");
      btn.disabled = true;
      if (status) status.textContent = "Menjalankan benchmark live vs precomputed...";
      try {
        const res = await fetch("/api/latency-test", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ catalog_idx: catIdx, device: dev }),
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const d = await res.json();
        if (status) status.textContent = `Selesai untuk "${d.book_title}" (${d.device})`;
        if (resBox) resBox.hidden = false;

        const kpis = $("#lat-test-kpis");
        if (kpis) {
          clearNode(kpis);
          [
            { label: "Live Total", val: `${fmt(d.live?.total_ms, 2)} ms` },
            { label: "Precomputed Total", val: `${fmt(d.precomputed?.total_ms, 2)} ms` },
            { label: "Speedup", val: `${fmt(d.speedup, 1)}x` },
            { label: "Reduksi Waktu", val: `${fmt(d.reduction_pct, 1)}%` },
          ].forEach((k) => {
            kpis.appendChild(
              el("div", { className: "kpi-card" }, el("span", { className: "kpi-label", text: k.label }), el("span", { className: "kpi-val", text: k.val }))
            );
          });
        }

        const tbody = $("#lat-test-tbody");
        if (tbody) {
          clearNode(tbody);
          const cols = ["Mode", "Stage 1A (ms)", "Stage 1B (ms)", "Stage 2 (ms)", "Total (ms)"];
          [
            { name: "Live SBERT", r: d.live || {} },
            { name: "Precomputed", r: d.precomputed || {} },
          ].forEach((item) => {
            const vals = [
              item.name,
              fmt(item.r.stage1a_ms, 2),
              fmt(item.r.stage1b_ms, 2),
              fmt(item.r.stage2_ms, 2),
              fmt(item.r.total_ms, 2),
            ];
            const tr = el("tr");
            vals.forEach((v, ci) => {
              tr.appendChild(el("td", { className: ci > 0 ? "num" : "", text: v, attrs: { "data-label": cols[ci] } }));
            });
            tbody.appendChild(tr);
          });
        }
      } catch (err) {
        if (status) status.textContent = `Gagal menjalankan tes latensi: ${err.message}`;
      } finally {
        btn.disabled = false;
      }
    });
  }

  // ---------- Tab 3: Offline Evaluation & Human Study ----------

  function fillDynamicTable(headSel, bodySel, tableData) {
    const head = $(headSel);
    const body = $(bodySel);
    if (!head || !body) return;
    clearNode(head);
    clearNode(body);

    const cols = tableData?.headers || tableData?.columns || [];
    const rows = tableData?.rows || [];
    if (!cols.length) return;

    const trH = el("tr");
    cols.forEach((c) => trH.appendChild(el("th", { text: noEmDash(c) })));
    head.appendChild(trH);

    rows.forEach((row) => {
      const tr = el("tr");
      cols.forEach((c, idx) => {
        const raw = Array.isArray(row) ? row[idx] : row[c];
        const isNum = typeof raw === "number" || (/^-?\d+(\.\d+)?$/.test(String(raw ?? "").trim()) && idx > 0);
        tr.appendChild(
          el("td", {
            className: isNum ? "num" : "",
            text: noEmDash(raw ?? "-"),
            attrs: { "data-label": noEmDash(c) },
          })
        );
      });
      body.appendChild(tr);
    });
  }

  function renderOfflineEval(ev) {
    if (!ev) return;
    fillDynamicTable("#offline-main-head", "#offline-main-body", ev.main_table);
    fillDynamicTable("#wilcoxon-head", "#wilcoxon-body", ev.wilcoxon_table);
    fillDynamicTable("#thr-eval-head", "#thr-eval-body", ev.threshold_table);

    const rawEl = $("#raw-eval-md");
    if (rawEl) rawEl.textContent = noEmDash(ev.raw_md || "eval.md tidak ditemukan.");

    renderOfflineCharts(ev.json || {});
  }

  function renderOfflineCharts(json) {
    const barsBox = $("#offline-bars-box");
    const sweepBox = $("#lambda-sweep-box");

    if (barsBox) {
      clearNode(barsBox);
      const ndcg = json.ndcg || {};
      const entries = Object.entries(ndcg);
      if (!entries.length) {
        barsBox.appendChild(el("div", { className: "empty-state", text: "Ringkasan metrik JSON belum tersedia." }));
      } else {
        const w = 580;
        const h = 240;
        const padL = 175;
        const padR = 65;
        const padT = 16;
        const padB = 20;
        const innerW = w - padL - padR;
        const innerH = h - padT - padB;
        const rowH = innerH / entries.length;
        const svg = svgEl("svg", { viewBox: `0 0 ${w} ${h}`, className: "svg-chart", role: "img", "aria-label": "Perbandingan nDCG@10 antar model" });

        entries.forEach(([name, val], i) => {
          const y = padT + i * rowH + rowH * 0.16;
          const bh = Math.max(12, rowH * 0.66);
          const bw = Math.max(4, Number(val || 0) * innerW);
          const isHighlight = name.toLowerCase().includes("hybrid") || name.toLowerCase().includes("trope");
          const color = isHighlight ? "#6366f1" : "#94a3b8";

          const lbl = svgEl("text", { x: padL - 8, y: y + bh * 0.72, "text-anchor": "end", className: "svg-label" });
          lbl.textContent = name.slice(0, 22);
          const rect = svgEl("rect", { x: padL, y, width: bw, height: bh, rx: 3, fill: color });
          const vTxt = svgEl("text", { x: padL + bw + 6, y: y + bh * 0.72, className: "svg-val" });
          vTxt.textContent = fmt(val, 4);

          svg.appendChild(lbl);
          svg.appendChild(rect);
          svg.appendChild(vTxt);
        });
        barsBox.appendChild(svg);
      }
    }

    if (sweepBox) {
      clearNode(sweepBox);
      const sweepMap = json.lam_sweep || {};
      const entries = Object.entries(sweepMap).sort((a, b) => Number(a[0]) - Number(b[0]));
      if (!entries.length) {
        sweepBox.appendChild(el("div", { className: "empty-state", text: "Data lambda sweep belum tersedia." }));
      } else {
        const w = 520;
        const h = 240;
        const padL = 48;
        const padR = 24;
        const padT = 22;
        const padB = 34;
        const innerW = w - padL - padR;
        const innerH = h - padT - padB;
        const svg = svgEl("svg", { viewBox: `0 0 ${w} ${h}`, className: "svg-chart", role: "img", "aria-label": "Kurva nDCG@10 terhadap lambda" });

        const vals = entries.map(([, v]) => Number(v || 0));
        const minV = Math.min(...vals, 0.45);
        const maxV = Math.max(...vals, 0.8);
        const span = Math.max(maxV - minV, 0.05);

        const pts = entries.map(([lam, v], i) => {
          const x = padL + (i / Math.max(entries.length - 1, 1)) * innerW;
          const y = padT + innerH - ((Number(v) - minV) / span) * innerH;
          return { x, y, lam, v: Number(v) };
        });

        const pathD = pts.map((p, i) => `${i === 0 ? "M" : "L"}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
        svg.appendChild(svgEl("path", { d: pathD, fill: "none", stroke: "#6366f1", "stroke-width": 2.5 }));

        pts.forEach((p, idx) => {
          svg.appendChild(svgEl("circle", { cx: p.x, cy: p.y, r: 4, fill: "#10b981" }));
          if (idx % 2 === 0 || idx === pts.length - 1) {
            const lbl = svgEl("text", { x: p.x, y: h - 10, "text-anchor": "middle", className: "svg-label" });
            lbl.textContent = String(p.lam);
            svg.appendChild(lbl);
          }
        });
        sweepBox.appendChild(svg);
      }
    }
  }

  // ---------- Human Study ----------

  function renderHumanStudy(hs) {
    if (!hs) return;
    renderHumanStudySummary(hs.summary);
    const items = hs.study_items?.queries || hs.study_items || [];
    renderHumanStudyForm(Array.isArray(items) ? items : []);
  }

  function renderHumanStudySummary(sum) {
    const note = $("#hp-source-note");
    const empty = $("#hp-empty-state");
    const dataView = $("#hp-data-view");
    const hasData = sum && sum.status === "ok" && Number(sum.n_rows || 0) > 0;

    if (!hasData) {
      if (note) note.textContent = "Belum ada respons tersimpan.";
      if (empty) empty.hidden = false;
      if (dataView) dataView.hidden = true;
      return;
    }

    if (empty) empty.hidden = true;
    if (dataView) dataView.hidden = false;
    if (note) {
      note.textContent = `${sum.n_respondents || 0} responden | ${sum.n_rows || 0} baris evaluasi`;
    }

    const kpis = $("#hp-kpis");
    if (kpis) {
      clearNode(kpis);
      [
        { label: "Responden", val: String(sum.n_respondents || 0) },
        { label: "Mean Relevance Hybrid", val: fmt(sum.hybrid_relevance_mean, 2) },
        { label: "Mean Relevance SBERT", val: fmt(sum.sbert_relevance_mean, 2) },
        { label: "Preferensi Hybrid", val: `${fmt(sum.hybrid_pref_pct, 1)}%` },
      ].forEach((k) => {
        kpis.appendChild(
          el("div", { className: "kpi-card" }, el("span", { className: "kpi-label", text: k.label }), el("span", { className: "kpi-val", text: k.val }))
        );
      });
    }

    const chartBox = $("#hp-chart-box");
    if (chartBox) {
      clearNode(chartBox);
      const w = 480;
      const h = 160;
      const svg = svgEl("svg", { viewBox: `0 0 ${w} ${h}`, className: "svg-chart", role: "img", "aria-label": "Skor relevansi rata-rata" });
      const items = [
        { label: "Hybrid", val: Number(sum.hybrid_relevance_mean || 0), color: "#6366f1" },
        { label: "SBERT", val: Number(sum.sbert_relevance_mean || 0), color: "#94a3b8" },
        { label: "Explainability", val: Number(sum.explainability_mean || 0), color: "#10b981" },
      ];
      items.forEach((it, i) => {
        const y = 20 + i * 44;
        const bw = Math.max(4, (it.val / 5) * 280);
        const lbl = svgEl("text", { x: 110, y: y + 20, "text-anchor": "end", className: "svg-label" });
        lbl.textContent = it.label;
        const rect = svgEl("rect", { x: 120, y, width: bw, height: 26, rx: 4, fill: it.color });
        const valT = svgEl("text", { x: 128 + bw, y: y + 19, className: "svg-val" });
        valT.textContent = `${fmt(it.val, 2)} / 5`;
        svg.appendChild(lbl);
        svg.appendChild(rect);
        svg.appendChild(valT);
      });
      chartBox.appendChild(svg);
    }

    const compBody = $("#hp-comp-body");
    if (compBody) {
      clearNode(compBody);
      const compCols = ["Metrik", "Nilai"];
      [
        ["Hybrid Relevance Mean", fmt(sum.hybrid_relevance_mean, 3)],
        ["SBERT Relevance Mean", fmt(sum.sbert_relevance_mean, 3)],
        ["Explainability Mean", fmt(sum.explainability_mean, 3)],
        ["Preferensi Hybrid (%)", `${fmt(sum.hybrid_pref_pct, 1)}%`],
      ].forEach((r) => {
        const tr = el("tr");
        r.forEach((v, ci) => {
          tr.appendChild(el("td", { className: ci > 0 ? "num" : "", text: v, attrs: { "data-label": compCols[ci] } }));
        });
        compBody.appendChild(tr);
      });
    }

    const statsNote = $("#hp-stats-note");
    if (statsNote) statsNote.textContent = sum.stats_note || "";

    const perqBody = $("#hp-perq-body");
    if (perqBody) {
      clearNode(perqBody);
      const pCols = ["Kueri", "N", "Hybrid Mean", "SBERT Mean", "Explainability", "Pref Hybrid"];
      (sum.per_query || []).forEach((q) => {
        const vals = [
          q.query_id || "-",
          String(q.n || 0),
          fmt(q.hybrid_mean, 2),
          fmt(q.sbert_mean, 2),
          fmt(q.explainability_mean, 2),
          `${fmt(q.hybrid_pref_pct, 1)}%`,
        ];
        const tr = el("tr");
        vals.forEach((v, ci) => {
          tr.appendChild(el("td", { className: ci > 0 ? "num" : "", text: v, attrs: { "data-label": pCols[ci] } }));
        });
        perqBody.appendChild(tr);
      });
    }
  }

  function renderHumanStudyForm(items) {
    const container = $("#hp-questions-container");
    if (!container) return;
    clearNode(container);
    if (!items.length) {
      container.appendChild(el("div", { className: "empty-state", text: "Paket kuesioner belum tersedia." }));
      return;
    }

    items.forEach((it) => {
      const qid = it.query_id || "Q";
      const listA = el("ul", { className: "blind-list" });
      (it.list_a || []).slice(0, 5).forEach((b) => listA.appendChild(el("li", { text: b.title || String(b) })));
      const listB = el("ul", { className: "blind-list" });
      (it.list_b || []).slice(0, 5).forEach((b) => listB.appendChild(el("li", { text: b.title || String(b) })));

      const card = el(
        "div",
        { className: "hp-q-card", dataset: { qid } },
        el("h4", { text: `${qid}: ${it.title || it.query_title || ""}` }),
        el("p", { className: "muted", text: stripHtml(it.description_short || it.query_synopsis || "") }),
        el(
          "div",
          { className: "blind-grid" },
          el("div", { className: "blind-col" }, el("strong", { text: "Sistem A" }), listA),
          el("div", { className: "blind-col" }, el("strong", { text: "Sistem B" }), listB)
        ),
        el(
          "div",
          { className: "hp-ratings-grid" },
          makeSelectField(`Rel. Sistem A (${qid})`, `rel_a_${qid}`, [1, 2, 3, 4, 5], 4),
          makeSelectField(`Rel. Sistem B (${qid})`, `rel_b_${qid}`, [1, 2, 3, 4, 5], 4),
          makeSelectField(`Explainability (${qid})`, `exp_${qid}`, [1, 2, 3, 4, 5], 4),
          makeSelectField(`Preferensi (${qid})`, `pref_${qid}`, ["Sistem A", "Sistem B", "Setara"], "Sistem A")
        )
      );
      container.appendChild(card);
    });
  }

  function makeSelectField(labelText, name, options, defVal) {
    const sel = el("select", { attrs: { name } });
    options.forEach((o) => {
      sel.appendChild(el("option", { text: String(o), attrs: { value: String(o) } }));
    });
    sel.value = String(defVal);
    return el("label", { className: "field-col" }, el("span", { text: labelText }), sel);
  }

  function initHumanStudyActions() {
    const csvInput = $("#hp-csv-input");
    if (csvInput) {
      csvInput.addEventListener("change", async (e) => {
        const file = e.target.files?.[0];
        if (!file) return;
        const text = await file.text();
        try {
          const res = await fetch("/api/human-study/upload-csv", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ filename: file.name, csv_text: text }),
          });
          if (!res.ok) throw new Error(`HTTP ${res.status}`);
          const d = await res.json();
          renderHumanStudySummary(d.summary);
        } catch (err) {
          showStatus(`Gagal upload CSV: ${err.message}`, true);
        }
      });
    }

    const form = $("#hp-respondent-form");
    if (form) {
      form.addEventListener("submit", async (e) => {
        e.preventDefault();
        const fb = $("#hp-submit-feedback");
        const respId = ($("#hp-resp-id")?.value || "").trim() || "R-anon";
        const notes = ($("#hp-notes")?.value || "").trim();
        const cards = $$(".hp-q-card", form);
        const answers = cards.map((c) => {
          const qid = c.dataset.qid;
          return {
            query_id: qid,
            relevance_a: Number($(`[name="rel_a_${qid}"]`, c)?.value || 4),
            relevance_b: Number($(`[name="rel_b_${qid}"]`, c)?.value || 4),
            explainability: Number($(`[name="exp_${qid}"]`, c)?.value || 4),
            preference: $(`[name="pref_${qid}"]`, c)?.value || "Sistem A",
          };
        });

        try {
          const res = await fetch("/api/human-study/submit", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ respondent_id: respId, notes, answers }),
          });
          if (!res.ok) throw new Error(`HTTP ${res.status}`);
          const d = await res.json();
          if (fb) fb.textContent = `Tersimpan untuk ${d.respondent_id}.`;
          if (d.summary) renderHumanStudySummary(d.summary);
        } catch (err) {
          if (fb) fb.textContent = `Gagal menyimpan: ${err.message}`;
        }
      });
    }
  }

  // ---------- Bootstrap ----------

  async function bootstrap() {
    initTheme();
    initMainTabs();
    initSubTabs();
    initInputEvents();
    initFusionBar();
    initMathControls();
    initLiveEvalSlider();
    initModal();
    initShelfModal();
    initHardwareRefresh();
    initLatencyRunner();
    initHumanStudyActions();

    try {
      const res = await fetch("/api/bootstrap");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const boot = await res.json();
      state.bootstrap = boot;

      const hdrMeta = $("#header-meta");
      if (hdrMeta) {
        hdrMeta.textContent = `${fmtInt(boot.catalog_size)} buku | ${fmtInt(boot.vocab_size)} tropes | ${boot.has_cuda ? boot.gpu_name || "CUDA" : "CPU"}`;
      }
      if (boot.hardware) renderHardwareSpecs(boot.hardware);

      populateInputControls(boot);
      setQueryMode("freetext");
      renderLatencySection(boot.latency);
      renderOfflineEval(boot.eval);
      renderHumanStudy(boot.human_study);

      await fetchRecommend();
    } catch (err) {
      showStatus(`Gagal memuat bootstrap: ${err.message}`, true);
    }
  }

  document.addEventListener("DOMContentLoaded", bootstrap);
})();

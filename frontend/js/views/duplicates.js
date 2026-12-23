// Duplicados exactos e imágenes visualmente muy similares con propuesta de limpieza.

import { api, thumbnailById, thumbnailUrl } from '../api.js';
import {
  confirmDialog, emptyState, formatBytes, formatNumber, h, plural, replace, showError, toast,
} from '../dom.js';
import { openDetail } from './library.js';

const EXACT_PAGE_SIZE = 30;

const THRESHOLDS = [
  ['0.95', 'Casi idénticas (95 %)'],
  ['0.90', 'Muy similares (90 % · Recomendado)'],
  ['0.85', 'Similares (85 %)'],
  ['0.80', 'Amplia (80 %)'],
];

export function mountDuplicates(root, initialTab) {
  const state = {
    tab: initialTab === 'exactos' ? 'exact' : 'similar',
    threshold: 0.90,
    similarGroups: [],
    dismissedCount: 0,
    exactTotal: 0,
    exactRecoverable: 0,
    categories: [],
    // Mapa: groupKey -> Set(image_id marcados para eliminar)
    selectedToDelete: new Map(),
    // Mapa: groupKey -> image_id elegido como mejor
    chosenBest: new Map(),
  };

  const tabsBar = h('div', { class: 'tabs' });
  const content = h('div', { class: 'stack' });

  root.append(h('div', { class: 'page' },
    h('header', { class: 'page-header' },
      h('h1', null, 'Duplicados y similares'),
      h('p', null, 'Identifica ráfagas y fotos visualmente casi iguales eligiendo automáticamente la mejor, o gestiona copias byte por byte. Las fotos eliminadas se envían a la Papelera de reciclaje de Windows.'),
    ),
    tabsBar,
    content,
  ));

  function groupKey(group) {
    return group.members.map((m) => m.id).sort((a, b) => a - b).join('-');
  }

  function renderTabs() {
    replace(tabsBar,
      h('button', {
        class: `button ${state.tab === 'similar' ? 'primary' : ''}`,
        onClick: () => { state.tab = 'similar'; renderTabs(); renderSimilarView(); },
      }, `Visualmente similares (${formatNumber(state.similarGroups.length)})`),
      h('button', {
        class: `button ${state.tab === 'exact' ? 'primary' : ''}`,
        onClick: () => { state.tab = 'exact'; renderTabs(); loadExactDuplicates(); },
      }, `Duplicados exactos (${formatNumber(state.exactTotal)})`),
    );
  }

  // -------------------------------------------------------------------------
  // Pestaña 1: Visualmente similares
  // -------------------------------------------------------------------------

  async function loadSimilarGroups() {
    replace(content, h('section', { class: 'card' }, h('p', { class: 'muted' }, 'Analizando similitud visual…')));
    try {
      const data = await api('/api/images/similar-groups', {
        params: { threshold: state.threshold.toFixed(2) },
      });
      state.similarGroups = data.groups;
      state.dismissedCount = data.dismissed_count ?? 0;
      state.selectedToDelete.clear();
      state.chosenBest.clear();
      for (const group of state.similarGroups) {
        const key = groupKey(group);
        state.chosenBest.set(key, group.best_image_id);
        state.selectedToDelete.set(
          key,
          new Set(group.members.filter((m) => m.id !== group.best_image_id).map((m) => m.id)),
        );
      }
      renderTabs();
      if (state.tab === 'similar') renderSimilarView();
    } catch (error) {
      showError(error);
    }
  }

  function allSelectedDeletionIds() {
    const ids = [];
    let bytes = 0;
    for (const group of state.similarGroups) {
      const key = groupKey(group);
      const selected = state.selectedToDelete.get(key);
      if (!selected) continue;
      for (const member of group.members) {
        if (selected.has(member.id)) {
          ids.push(member.id);
          bytes += member.size ?? 0;
        }
      }
    }
    return { ids, bytes };
  }

  let toolbarSummary = null;
  let deleteAllButton = null;

  function updateToolbarTotals() {
    const { ids: totalIds, bytes: totalBytes } = allSelectedDeletionIds();
    if (deleteAllButton) {
      deleteAllButton.disabled = totalIds.length === 0;
      deleteAllButton.textContent = totalIds.length
        ? `Eliminar propuestas (${formatNumber(totalIds.length)} · ${formatBytes(totalBytes)})`
        : 'Sin fotos marcadas';
    }
    if (toolbarSummary) {
      toolbarSummary.textContent = state.similarGroups.length
        ? `${plural(state.similarGroups.length, 'grupo')} · ${plural(totalIds.length, 'foto marcada', 'fotos marcadas')} para eliminar (${formatBytes(totalBytes)} recuperables)`
        : 'No se encontraron grupos con esta sensibilidad.';
    }
  }

  function renderSimilarView() {
    const thresholdSelect = h('select', {
      class: 'select',
      'aria-label': 'Sensibilidad de similitud',
      onChange: () => {
        state.threshold = Number(thresholdSelect.value);
        loadSimilarGroups();
      },
    }, THRESHOLDS.map(([value, label]) => h('option', {
      value, selected: Number(value) === state.threshold,
    }, label)));

    deleteAllButton = h('button', {
      class: 'button danger',
      onClick: () => {
        const { ids, bytes } = allSelectedDeletionIds();
        confirmAndDelete(ids, bytes);
      },
    });
    toolbarSummary = h('p', { class: 'muted small' });
    updateToolbarTotals();

    const toolbar = h('section', { class: 'card' },
      h('div', { class: 'row spread' },
        h('label', { class: 'field' }, 'Sensibilidad', thresholdSelect),
        h('div', { class: 'row' },
          state.dismissedCount > 0
            ? h('button', { class: 'button ghost small', onClick: resetDismissed }, 'Restaurar ignorados')
            : null,
          deleteAllButton,
        ),
      ),
      toolbarSummary,
    );

    if (!state.similarGroups.length) {
      replace(content,
        toolbar,
        emptyState(
          'No hay imágenes muy similares',
          'Si tienes ráfagas o tomas parecidas, prueba bajar la sensibilidad o analiza tus carpetas primero.',
        ),
      );
      return;
    }

    replace(content, toolbar, ...state.similarGroups.map(similarGroupCard));
  }

  function similarGroupCard(group) {
    const key = groupKey(group);
    const selected = state.selectedToDelete.get(key) ?? new Set();
    const bestId = state.chosenBest.get(key) ?? group.best_image_id;
    const groupDeleteIds = group.members.filter((m) => selected.has(m.id)).map((m) => m.id);
    const groupDeleteBytes = group.members
      .filter((m) => selected.has(m.id))
      .reduce((sum, m) => sum + (m.size ?? 0), 0);

    const card = h('section', { class: 'card similar-group' },
      h('div', { class: 'row spread' },
        h('div', { class: 'shrink' },
          h('div', { class: 'row' },
            h('h3', null, `${plural(group.count, 'foto similar', 'fotos similares')} · ${Math.round(group.avg_similarity * 100)} %`),
            h('span', { class: 'badge accent' }, `★ ${group.best_reason}`),
          ),
          h('p', { class: 'muted small' },
            groupDeleteIds.length
              ? `Propuesta: conservar ${plural(group.count - groupDeleteIds.length, 'foto')} y eliminar ${plural(groupDeleteIds.length, 'foto')} (${formatBytes(groupDeleteBytes)}).`
              : 'No hay fotos marcadas para eliminar en este grupo.'),
        ),
        h('div', { class: 'row' },
          h('button', {
            class: 'button ghost small',
            onClick: () => dismissGroup(group),
          }, 'No son iguales'),
          h('button', {
            class: 'button danger small',
            disabled: groupDeleteIds.length === 0,
            onClick: () => confirmAndDelete(groupDeleteIds, groupDeleteBytes),
          }, groupDeleteIds.length ? `Eliminar (${groupDeleteIds.length})` : 'Eliminar'),
        ),
      ),
      h('div', { class: 'similar-members' }, group.members.map((member, index) => {
        const marked = selected.has(member.id);
        const isBest = member.id === bestId;
        const dimensions = member.width && member.height ? `${member.width} × ${member.height}` : '';

        return h('div', { class: `similar-item ${marked ? 'to-delete' : 'to-keep'}` },
          h('button', {
            class: 'similar-thumb',
            type: 'button',
            title: `Ver ${member.filename} en grande`,
            onClick: () => openDetail(group.members, index, { categories: state.categories }),
          },
            h('img', { src: thumbnailUrl(member), alt: member.filename, loading: 'lazy', decoding: 'async' }),
            h('span', { class: `badge ${marked ? 'danger' : 'accent'}` },
              marked ? 'Para eliminar' : isBest ? '★ Mejor propuesta' : 'Conservar'),
          ),
          h('div', { class: 'similar-info' },
            h('strong', { class: 'path', title: member.path }, member.filename),
            h('span', { class: 'muted small' },
              [dimensions, formatBytes(member.size)].filter(Boolean).join(' · ')),
            h('span', { class: 'muted small' },
              `Calidad ${Math.round(member.quality_score)}/100 · Similitud ${Math.round(member.similarity * 100)} %`),
          ),
          h('div', { class: 'similar-actions' },
            h('label', { class: 'check small' },
              h('input', {
                type: 'checkbox',
                checked: marked,
                onChange: (event) => {
                  if (event.target.checked) selected.add(member.id);
                  else selected.delete(member.id);
                  card.replaceWith(similarGroupCard(group));
                  updateToolbarTotals();
                },
              }),
              'Eliminar',
            ),
            !isBest
              ? h('button', {
                class: 'button ghost small',
                type: 'button',
                onClick: () => {
                  state.chosenBest.set(key, member.id);
                  selected.clear();
                  for (const other of group.members) {
                    if (other.id !== member.id) selected.add(other.id);
                  }
                  card.replaceWith(similarGroupCard(group));
                  updateToolbarTotals();
                },
              }, 'Elegir como mejor')
              : null,
          ),
        );
      })),
    );
    return card;
  }

  async function dismissGroup(group) {
    try {
      await api('/api/images/similar-groups/dismiss', {
        method: 'POST',
        body: { image_ids: group.members.map((m) => m.id) },
      });
      toast('Grupo descartado: no volverá a proponerse.');
      await loadSimilarGroups();
    } catch (error) {
      showError(error);
    }
  }

  async function resetDismissed() {
    try {
      await api('/api/images/similar-groups/reset-dismissed', { method: 'POST' });
      toast('Grupos ignorados restaurados.');
      await loadSimilarGroups();
    } catch (error) {
      showError(error);
    }
  }

  async function confirmAndDelete(imageIds, bytes) {
    if (!imageIds.length) return;
    const accepted = await confirmDialog({
      title: `¿Enviar ${plural(imageIds.length, 'foto')} a la papelera?`,
      body: `Se liberarán al menos ${formatBytes(bytes)} (más sus archivos asociados .CR3/.XMP si existen) y se quitarán de la biblioteca. Podrás recuperarlas desde la Papelera de reciclaje de Windows si cambias de opinión.`,
      accept: `Eliminar ${plural(imageIds.length, 'foto')}`,
      danger: true,
    });
    if (!accepted) return;
    try {
      const result = await api('/api/images/delete', {
        method: 'POST',
        body: { image_ids: imageIds },
      });
      if (result.failed?.length) {
        toast(
          `Se eliminaron ${formatNumber(result.deleted.length)} fotos; ${formatNumber(result.failed.length)} no se pudieron eliminar.`,
          'error',
        );
      } else {
        const compNote = result.companions_deleted
          ? ` y ${plural(result.companions_deleted, 'archivo asociado', 'archivos asociados')}`
          : '';
        toast(`Se enviaron ${plural(result.deleted.length, 'foto')}${compNote} a la papelera (${formatBytes(result.freed_bytes)}).`);
      }
      window.dispatchEvent(new CustomEvent('organizador:stats'));
      await loadSimilarGroups();
      await loadExactCount();
    } catch (error) {
      showError(error);
    }
  }

  // -------------------------------------------------------------------------
  // Pestaña 2: Duplicados exactos (byte por byte)
  // -------------------------------------------------------------------------

  async function loadExactCount() {
    try {
      const data = await api('/api/images/duplicates', { params: { page: 1, page_size: 1 } });
      state.exactTotal = data.total;
      state.exactRecoverable = data.recoverable_bytes;
      renderTabs();
    } catch {
      // Silencioso en carga de conteo.
    }
  }

  function loadExactDuplicates() {
    const summary = h('p', { class: 'muted small' });
    const list = h('div', { class: 'stack' });
    const more = h('div');
    let page = 1;
    let loaded = 0;

    replace(content,
      h('section', { class: 'card' },
        h('p', { class: 'muted small' }, 'Archivos idénticos byte por byte. Al organizar, las copias sobrantes van a _Duplicados: nada se elimina automáticamente.'),
        summary,
      ),
      list,
      more,
    );

    async function keep(group, member) {
      try {
        await api(`/api/images/duplicates/${group.id}/keep`, {
          method: 'POST',
          body: { image_id: member.id },
        });
        group.canonical_image_id = member.id;
        toast('Se conservará esta copia.');
      } catch (error) {
        showError(error);
      }
    }

    function groupCard(group) {
      return h('section', { class: 'card dup-group' },
        h('img', { src: thumbnailById(group.canonical_image_id), alt: '', loading: 'lazy' }),
        h('div', null,
          h('h3', null, `${group.copies} copias · ${formatBytes(group.size)} cada una`),
          h('p', { class: 'muted small' }, 'Elige la copia que se queda en su categoría:'),
          h('fieldset', { style: 'border:0;margin:6px 0 0;padding:0' },
            h('legend', { hidden: true }, 'Copia que se conserva'),
            group.members.map((member) => h('label', { class: 'dup-member' },
              h('input', {
                type: 'radio',
                name: `grupo-${group.id}`,
                checked: member.id === group.canonical_image_id,
                onChange: () => keep(group, member),
              }),
              h('span', { class: 'path' }, member.path),
            )),
          ),
        ),
      );
    }

    async function fetchPage() {
      try {
        const data = await api('/api/images/duplicates', { params: { page, page_size: EXACT_PAGE_SIZE } });
        state.exactTotal = data.total;
        state.exactRecoverable = data.recoverable_bytes;
        renderTabs();
        if (page === 1) {
          summary.textContent = data.total
            ? `${plural(data.total, 'grupo')} · ${formatBytes(data.recoverable_bytes)} en copias sobrantes`
            : '';
          replace(list, data.total ? null : emptyState('Sin duplicados exactos', 'No se encontraron archivos idénticos en lo analizado.'));
        }
        list.append(...data.groups.map(groupCard));
        loaded += data.groups.length;
        page += 1;
        replace(more, loaded < data.total
          ? h('button', { class: 'button', onClick: fetchPage }, `Ver más (quedan ${formatNumber(data.total - loaded)})`)
          : null);
      } catch (error) {
        showError(error);
      }
    }

    fetchPage();
  }

  api('/api/categories').then(({ categories }) => { state.categories = categories; }).catch(() => {});
  renderTabs();
  loadExactCount();
  if (state.tab === 'exact') {
    loadExactDuplicates();
    loadSimilarGroups();
  } else {
    loadSimilarGroups();
  }

  return {};
}

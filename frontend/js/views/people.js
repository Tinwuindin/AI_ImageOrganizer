// Catálogo de personas: detección facial, gestión de identidades y galería por persona.

import { api, faceCropUrl, thumbnailUrl } from '../api.js';
import {
  confirmDialog, emptyState, formatDate, formatDuration, formatNumber, h, icon, plural,
  progressBar, replace, showError, toast,
} from '../dom.js';
import { jobIsActive, jobStarted } from '../jobs.js';
import { openDetail } from './library.js';

const PAGE_SIZE = 60;

function personDisplayName(person) {
  return person.name?.trim() || `Sin nombre #${person.id}`;
}

export function mountPeople(root, personIdParam) {
  if (personIdParam && /^\d+$/.test(personIdParam)) {
    return mountPersonDetail(root, Number(personIdParam));
  }
  return mountPeopleCatalog(root);
}

// ---------------------------------------------------------------------------
// Vista principal: catálogo de personas
// ---------------------------------------------------------------------------

function mountPeopleCatalog(root) {
  const state = {
    query: '',
    includeHidden: false,
    onlyMultiple: false,
    people: [],
    info: null,
    job: null,
  };

  const requirements = h('div');
  const progressBox = h('div');
  const statsBar = h('p', { class: 'muted small' });
  const grid = h('div', { class: 'people-grid' });
  const emptyHolder = h('div');

  const scanButton = h('button', { class: 'button primary', onClick: startScan }, 'Detectar personas');
  const cancelButton = h('button', { class: 'button danger', onClick: cancelScan, hidden: true }, 'Cancelar');
  const reclusterButton = h('button', { class: 'button', onClick: recluster }, 'Reagrupar sin nombre');

  const searchInput = h('input', {
    class: 'input grow',
    type: 'search',
    placeholder: 'Buscar persona por nombre…',
    'aria-label': 'Buscar persona por nombre',
  });
  const onlyMultiple = h('input', {
    type: 'checkbox',
    onChange: () => { state.onlyMultiple = onlyMultiple.checked; loadPeople(); },
  });
  const includeHidden = h('input', {
    type: 'checkbox',
    onChange: () => { state.includeHidden = includeHidden.checked; loadPeople(); },
  });

  let searchTimer = null;
  searchInput.addEventListener('input', () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => {
      state.query = searchInput.value.trim();
      loadPeople();
    }, 180);
  });

  root.append(h('div', { class: 'page' },
    h('header', { class: 'page-header' },
      h('h1', null, 'Personas'),
      h('p', null, 'Detecta rostros en tus fotos analizadas y agrupa automáticamente a cada persona para encontrar todas las fotos donde aparece.'),
    ),
    requirements,
    h('section', { class: 'card' },
      h('div', { class: 'row spread' },
        h('div', { class: 'row' }, scanButton, cancelButton, reclusterButton),
        statsBar,
      ),
    ),
    progressBox,
    h('div', { class: 'row' },
      searchInput,
      h('label', { class: 'check small' }, onlyMultiple, '2 o más fotos'),
      h('label', { class: 'check small' }, includeHidden, 'Mostrar ocultas'),
    ),
    emptyHolder,
    grid,
  ));

  function updateControls() {
    const busy = jobIsActive(state.job);
    const facesRunning = busy && state.job?.kind === 'faces';
    const ready = state.info ? state.info.ready : true;
    const pending = state.info?.pending_images ?? 0;

    scanButton.disabled = busy || !ready || pending === 0;
    if (facesRunning) {
      scanButton.textContent = 'Detectando…';
    } else if (pending > 0) {
      scanButton.textContent = `Detectar personas (${formatNumber(pending)} pendientes)`;
    } else {
      scanButton.textContent = 'Todo escaneado';
    }
    cancelButton.hidden = !facesRunning;
    cancelButton.disabled = state.job?.state === 'cancelling';
    reclusterButton.disabled = busy || (state.info?.total_faces ?? 0) === 0;
  }

  function renderProgress() {
    const job = state.job;
    if (!job || job.kind !== 'faces' || !jobIsActive(job)) {
      replace(progressBox);
      return;
    }
    const stageLabel = job.stage === 'face_cluster'
      ? 'Agrupando rostros en personas…'
      : 'Detectando rostros en las fotos…';
    const parts = [];
    if (job.total) parts.push(`${formatNumber(job.done)} de ${formatNumber(job.total)}`);
    if (job.rate_per_second) {
      parts.push(job.rate_per_second >= 1
        ? `${job.rate_per_second.toFixed(1)} img/s`
        : `${(1 / job.rate_per_second).toFixed(1)} s/img`);
    }
    if (job.eta_seconds) parts.push(`quedan ${formatDuration(job.eta_seconds)}`);

    replace(progressBox, h('section', { class: 'card' },
      h('div', { class: 'row spread' },
        h('h2', null, job.state === 'cancelling' ? 'Cancelando detección…' : stageLabel),
        h('span', { class: 'muted small' }, parts.join(' · ')),
      ),
      progressBar(job.done, job.total),
    ));
  }

  async function startScan() {
    try {
      jobStarted(await api('/api/people/scan', { method: 'POST' }));
    } catch (error) {
      showError(error);
    }
  }

  async function cancelScan() {
    try {
      await api('/api/pipeline/cancel', { method: 'POST' });
      toast('Cancelando: se guarda lo escaneado y se agrupan los rostros encontrados.');
    } catch (error) {
      showError(error);
    }
  }

  async function recluster() {
    try {
      const result = await api('/api/people/recluster', { method: 'POST' });
      toast(`Catálogo reagrupado (${plural(result.new_people, 'grupo nuevo', 'grupos nuevos')}).`);
      await refreshAll();
    } catch (error) {
      showError(error);
    }
  }

  function personCard(person) {
    const named = Boolean(person.name?.trim());
    return h('a', {
      class: `person-card ${person.hidden ? 'is-hidden' : ''}`,
      href: `#/personas/${person.id}`,
    },
      h('div', { class: 'person-avatar' },
        person.cover_face_id
          ? h('img', { src: faceCropUrl(person.cover_face_id), alt: '', loading: 'lazy', decoding: 'async' })
          : icon('people'),
        person.hidden ? h('span', { class: 'flag' }, 'Oculta') : null,
      ),
      h('div', { class: 'person-meta' },
        h('strong', { class: named ? null : 'unnamed' }, personDisplayName(person)),
        h('span', { class: 'muted small' }, plural(person.photo_count, 'foto')),
      ),
    );
  }

  async function loadInfo() {
    try {
      state.info = await api('/api/people/info');
      replace(requirements, state.info.ready ? null : h('div', { class: 'notice' },
        `Faltan los modelos faciales: ${state.info.missing.join(', ')}. Descárgalos una vez con `,
        h('code', null, 'python scripts/download_models.py'),
        '.',
      ));
      const parts = [
        plural(state.info.people_count, 'persona'),
        plural(state.info.total_faces, 'rostro'),
        `${formatNumber(state.info.scanned_images)} fotos escaneadas`,
      ];
      if (state.info.hidden_people_count) {
        parts.push(`${formatNumber(state.info.hidden_people_count)} ocultas`);
      }
      statsBar.textContent = parts.join(' · ');
      updateControls();
    } catch (error) {
      showError(error);
    }
  }

  async function loadPeople() {
    try {
      const { people } = await api('/api/people', {
        params: {
          include_hidden: state.includeHidden ? 'true' : null,
          min_photos: state.onlyMultiple ? 2 : 1,
          q: state.query || null,
        },
      });
      state.people = people;
      replace(grid, people.map(personCard));
      if (people.length > 0) {
        replace(emptyHolder);
      } else if (state.query || state.onlyMultiple) {
        replace(emptyHolder, emptyState('Sin coincidencias', 'Prueba con otro nombre o ajusta los filtros.'));
      } else if (state.info && state.info.pending_images > 0) {
        replace(emptyHolder, emptyState(
          'Aún no hay personas catalogadas',
          `Tienes ${plural(state.info.pending_images, 'foto')} listas para analizar. Pulsa «Detectar personas» para encontrar rostros y agruparlos.`,
          state.info.ready ? h('button', { class: 'button primary', onClick: startScan }, 'Detectar personas') : null,
        ));
      } else {
        replace(emptyHolder, emptyState(
          'No se detectaron rostros',
          'Cuando analices carpetas con fotos de personas, podrás detectarlas y agruparlas aquí.',
          h('a', { class: 'button primary', href: '#/analisis' }, 'Ir a Análisis'),
        ));
      }
    } catch (error) {
      showError(error);
    }
  }

  async function refreshAll() {
    await loadInfo();
    await loadPeople();
  }

  refreshAll();

  let wasActive = false;
  return {
    unmount: () => clearTimeout(searchTimer),
    onJob(job) {
      state.job = job;
      updateControls();
      renderProgress();
      const active = jobIsActive(job);
      if (wasActive && !active && job.kind === 'faces') {
        const s = job.summary?.faces;
        if (job.state === 'failed') {
          toast(`La detección falló: ${job.error}`, 'error');
        } else if (s) {
          toast(`Detección terminada: ${plural(s.detected, 'rostro')} en ${plural(s.scanned, 'foto')}.`);
        }
        refreshAll();
      }
      wasActive = active;
    },
  };
}

// ---------------------------------------------------------------------------
// Vista de detalle de una persona: todas sus fotos + gestión de rostros
// ---------------------------------------------------------------------------

function mountPersonDetail(root, personId) {
  const state = {
    person: null,
    tab: 'photos', // 'photos' | 'faces'
    sort: 'date_desc',
    photos: [],
    photoTotal: 0,
    photoPage: 1,
    photoExhausted: false,
    photoLoading: false,
    faces: [],
    faceTotal: 0,
    categories: [],
    token: 0,
  };

  const headerCard = h('section', { class: 'card' });
  const tabsBar = h('div', { class: 'row spread' });
  const body = h('div');
  const sentinel = h('div', { class: 'sentinel' });

  root.append(h('div', { class: 'page' },
    h('div', { class: 'row' },
      h('a', { class: 'button ghost', href: '#/personas' }, '← Todas las personas'),
    ),
    headerCard,
    tabsBar,
    body,
    sentinel,
  ));

  async function loadPerson() {
    try {
      state.person = await api(`/api/people/${personId}`);
      renderHeader();
      renderTabs();
    } catch (error) {
      showError(error);
      window.location.hash = '#/personas';
    }
  }

  function renderHeader() {
    const person = state.person;
    if (!person) return;
    const nameInput = h('input', {
      class: 'input grow',
      value: person.name ?? '',
      placeholder: 'Escribe el nombre de esta persona…',
      'aria-label': 'Nombre de la persona',
      maxLength: 80,
    });

    replace(headerCard,
      h('div', { class: 'person-hero' },
        h('div', { class: 'person-hero-avatar' },
          person.cover_face_id
            ? h('img', { src: faceCropUrl(person.cover_face_id), alt: '' })
            : icon('people'),
        ),
        h('div', { class: 'person-hero-info' },
          h('div', { class: 'row' },
            h('h1', null, personDisplayName(person)),
            person.hidden ? h('span', { class: 'badge warning' }, 'Oculta') : null,
          ),
          h('p', { class: 'muted small' },
            `${plural(person.photo_count, 'foto')} · ${plural(person.face_count, 'rostro detectado', 'rostros detectados')}`),
          h('form', {
            class: 'row',
            onSubmit: async (event) => {
              event.preventDefault();
              try {
                state.person = await api(`/api/people/${person.id}`, {
                  method: 'PATCH',
                  body: { name: nameInput.value },
                });
                renderHeader();
                toast('Nombre guardado.');
              } catch (error) {
                showError(error);
              }
            },
          },
            nameInput,
            h('button', { class: 'button primary', type: 'submit' }, 'Guardar nombre'),
          ),
          h('div', { class: 'row' },
            h('button', { class: 'button', onClick: openMergeDialog }, 'Fusionar con otra persona…'),
            h('button', { class: 'button', onClick: toggleHidden },
              person.hidden ? 'Mostrar en el catálogo' : 'Ocultar persona'),
          ),
        ),
      ),
    );
  }

  async function toggleHidden() {
    try {
      state.person = await api(`/api/people/${personId}`, {
        method: 'PATCH',
        body: { hidden: !state.person.hidden },
      });
      renderHeader();
      toast(state.person.hidden ? 'Persona ocultada del catálogo.' : 'Persona visible de nuevo.');
    } catch (error) {
      showError(error);
    }
  }

  async function openMergeDialog() {
    try {
      const { people } = await api('/api/people', { params: { include_hidden: 'true' } });
      const candidates = people.filter((other) => other.id !== personId);
      if (!candidates.length) {
        toast('No hay otras personas con las que fusionar.');
        return;
      }
      const selected = await pickPersonDialog({
        title: `Fusionar «${personDisplayName(state.person)}» con…`,
        subtitle: 'Todas las fotos y rostros pasarán a la persona que elijas.',
        candidates,
      });
      if (!selected) return;
      const merged = await api(`/api/people/${personId}/merge`, {
        method: 'POST',
        body: { target_person_id: selected.id },
      });
      toast(`Fusionado con «${personDisplayName(merged)}».`);
      window.location.hash = `#/personas/${merged.id}`;
    } catch (error) {
      showError(error);
    }
  }

  function renderTabs() {
    const person = state.person;
    if (!person) return;
    const sortSelect = h('select', {
      class: 'select',
      'aria-label': 'Ordenar fotos',
      onChange: () => { state.sort = sortSelect.value; reloadPhotos(); },
    },
      h('option', { value: 'date_desc', selected: state.sort === 'date_desc' }, 'Más recientes'),
      h('option', { value: 'date_asc', selected: state.sort === 'date_asc' }, 'Más antiguas'),
      h('option', { value: 'name', selected: state.sort === 'name' }, 'Por nombre'),
      h('option', { value: 'size', selected: state.sort === 'size' }, 'Más pesadas'),
    );

    replace(tabsBar,
      h('div', { class: 'tabs' },
        h('button', {
          class: `button ${state.tab === 'photos' ? 'primary' : ''}`,
          onClick: () => { state.tab = 'photos'; renderTabs(); reloadPhotos(); },
        }, `Fotos (${formatNumber(person.photo_count)})`),
        h('button', {
          class: `button ${state.tab === 'faces' ? 'primary' : ''}`,
          onClick: () => { state.tab = 'faces'; renderTabs(); loadFaces(); },
        }, `Rostros (${formatNumber(person.face_count)})`),
      ),
      state.tab === 'photos' ? sortSelect : null,
    );
  }

  // --- Pestaña de Fotos ---

  const photoGrid = h('div', { class: 'grid' });

  function reloadPhotos() {
    state.token += 1;
    state.photos = [];
    state.photoTotal = 0;
    state.photoPage = 1;
    state.photoExhausted = false;
    state.photoLoading = false;
    photoGrid.textContent = '';
    replace(body, photoGrid);
    loadNextPhotoPage();
  }

  function photoTile(item, index) {
    return h('button', {
      class: 'tile',
      title: item.filename,
      'aria-label': item.description || item.filename,
      onClick: () => openDetail(state.photos, index, { categories: state.categories }),
    },
      h('img', { src: thumbnailUrl(item), alt: '', loading: 'lazy', decoding: 'async' }),
      h('span', { class: 'caption' }, item.date_taken ? formatDate(item.date_taken) : item.filename),
    );
  }

  async function loadNextPhotoPage() {
    if (state.tab !== 'photos' || state.photoLoading || state.photoExhausted) return;
    state.photoLoading = true;
    const token = state.token;
    sentinel.textContent = 'Cargando…';
    try {
      const result = await api(`/api/people/${personId}/photos`, {
        params: { sort: state.sort, page: state.photoPage, page_size: PAGE_SIZE },
      });
      if (token !== state.token) return;
      const offset = state.photos.length;
      state.photoTotal = result.total;
      state.photoPage += 1;
      state.photos.push(...result.items);
      state.photoExhausted = state.photos.length >= result.total;
      photoGrid.append(...result.items.map((item, idx) => photoTile(item, offset + idx)));
      if (result.total === 0) {
        replace(body, emptyState('Sin fotos', 'Esta persona ya no tiene fotos activas.'));
      }
    } catch (error) {
      showError(error);
      state.photoExhausted = true;
    } finally {
      if (token === state.token) {
        state.photoLoading = false;
        sentinel.textContent = '';
      }
    }
  }

  // --- Pestaña de Rostros (portada, reasignar, ignorar) ---

  async function loadFaces() {
    sentinel.textContent = '';
    try {
      const { faces } = await api(`/api/people/${personId}/faces`, { params: { page_size: 200 } });
      state.faces = faces;
      if (!faces.length) {
        replace(body, emptyState('Sin rostros', 'No quedan rostros asignados a esta persona.'));
        return;
      }
      replace(body, h('div', { class: 'faces-grid' }, faces.map(faceCard)));
    } catch (error) {
      showError(error);
    }
  }

  function faceCard(face) {
    return h('div', { class: 'card face-card' },
      h('div', { class: 'face-card-media' },
        h('img', { src: faceCropUrl(face.id), alt: face.filename, loading: 'lazy' }),
        face.is_cover ? h('span', { class: 'badge accent' }, 'Portada') : null,
      ),
      h('p', { class: 'small muted path', title: face.filename }, face.filename),
      h('div', { class: 'face-card-actions' },
        !face.is_cover
          ? h('button', { class: 'button ghost small', onClick: () => setCover(face.id) }, 'Usar de portada')
          : null,
        h('button', { class: 'button ghost small', onClick: () => reassignFace(face) }, 'Reasignar…'),
        h('button', { class: 'button ghost danger small', onClick: () => ignoreFace(face) }, 'Ignorar'),
      ),
    );
  }

  async function setCover(faceId) {
    try {
      state.person = await api(`/api/people/${personId}`, {
        method: 'PATCH',
        body: { cover_face_id: faceId },
      });
      renderHeader();
      loadFaces();
      toast('Portada actualizada.');
    } catch (error) {
      showError(error);
    }
  }

  async function reassignFace(face) {
    try {
      const { people } = await api('/api/people', { params: { include_hidden: 'true' } });
      const candidates = people.filter((other) => other.id !== personId);
      const choice = await pickPersonDialog({
        title: 'Mover este rostro a…',
        subtitle: 'Elige a qué persona pertenece, o sepáralo como una persona nueva.',
        candidates,
        allowCreateNew: true,
      });
      if (!choice) return;
      const bodyPayload = choice.createNew
        ? { create_new: true, new_name: choice.newName ?? '' }
        : { person_id: choice.id };
      await api(`/api/people/faces/${face.id}`, { method: 'PATCH', body: bodyPayload });
      toast('Rostro reasignado.');
      await refreshAfterFaceChange();
    } catch (error) {
      showError(error);
    }
  }

  async function ignoreFace(face) {
    const accepted = await confirmDialog({
      title: '¿Ignorar este rostro?',
      body: 'Se quitará de esta persona y no volverá a aparecer en el catálogo.',
      accept: 'Ignorar',
      danger: true,
    });
    if (!accepted) return;
    try {
      await api(`/api/people/faces/${face.id}`, { method: 'PATCH', body: { ignored: true } });
      toast('Rostro ignorado.');
      await refreshAfterFaceChange();
    } catch (error) {
      showError(error);
    }
  }

  async function refreshAfterFaceChange() {
    try {
      state.person = await api(`/api/people/${personId}`);
      renderHeader();
      renderTabs();
      loadFaces();
    } catch {
      // Si era el último rostro, la persona se eliminó automáticamente.
      window.location.hash = '#/personas';
    }
  }

  const observer = new IntersectionObserver((entries) => {
    if (entries.some((entry) => entry.isIntersecting)) loadNextPhotoPage();
  }, { root, rootMargin: '600px' });
  observer.observe(sentinel);

  api('/api/categories').then(({ categories }) => { state.categories = categories; }).catch(() => {});
  loadPerson().then(reloadPhotos);

  let wasActive = false;
  return {
    unmount: () => observer.disconnect(),
    onJob(job) {
      const active = jobIsActive(job);
      if (wasActive && !active && job.kind === 'faces') {
        loadPerson().then(() => {
          if (state.tab === 'photos') reloadPhotos();
          else loadFaces();
        });
      }
      wasActive = active;
    },
  };
}

// Diálogo reutilizable para elegir otra persona (fusionar o reasignar rostro).
function pickPersonDialog({ title, subtitle, candidates, allowCreateNew = false }) {
  return new Promise((resolve) => {
    let result = null;
    const filter = h('input', {
      class: 'input',
      type: 'search',
      placeholder: 'Filtrar personas…',
      'aria-label': 'Filtrar personas',
    });
    const list = h('div', { class: 'picker-list' });
    const newNameInput = allowCreateNew
      ? h('input', { class: 'input grow', placeholder: 'Nombre opcional de la nueva persona', maxLength: 80 })
      : null;

    const dialog = h('dialog', { class: 'confirm picker-dialog' },
      h('h2', null, title),
      h('p', { class: 'muted small' }, subtitle),
      allowCreateNew
        ? h('form', {
          class: 'row',
          onSubmit: (event) => {
            event.preventDefault();
            result = { createNew: true, newName: newNameInput.value.trim() };
            dialog.close();
          },
        }, newNameInput, h('button', { class: 'button primary', type: 'submit' }, 'Crear nueva'))
        : null,
      candidates.length ? filter : null,
      list,
      h('div', { class: 'row' },
        h('button', { class: 'button', type: 'button', onClick: () => dialog.close() }, 'Cancelar'),
      ),
    );

    function renderList() {
      const q = filter.value.trim().toLowerCase();
      const filtered = q
        ? candidates.filter((p) => personDisplayName(p).toLowerCase().includes(q))
        : candidates;
      replace(list, filtered.length
        ? filtered.map((person) => h('button', {
          class: 'picker-item',
          type: 'button',
          onClick: () => {
            result = person;
            dialog.close();
          },
        },
          person.cover_face_id
            ? h('img', { src: faceCropUrl(person.cover_face_id), alt: '', loading: 'lazy' })
            : icon('people'),
          h('span', { class: 'grow' }, personDisplayName(person)),
          h('span', { class: 'muted small' }, plural(person.photo_count, 'foto')),
        ))
        : h('p', { class: 'muted small' }, 'Sin coincidencias.'));
    }

    filter.addEventListener('input', renderList);
    dialog.addEventListener('close', () => {
      dialog.remove();
      resolve(result);
    });
    dialog.addEventListener('click', (event) => {
      if (event.target === dialog) dialog.close();
    });

    renderList();
    document.body.append(dialog);
    dialog.showModal();
  });
}

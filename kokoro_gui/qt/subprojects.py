"""Subprojects (phase 4, grill NP1-NP8): the app half.

A subproject is a `.tbaw` placed on another one's timeline as a nested clip
(`Clip.source == "nested"`, `Clip.child`). `SubprojectsMixin` gives
`QtTTSApp` the tree of open projects (`root`, `children`, `focus`,
`level`, kokoro_gui/qt/open_projects.py) and what it takes to work in it:

- Opening a child lazily, the first time its block is selected or entered,
  through the same steps a root takes (`inspect_bundle`,
  `choose_project_dir`, the lock, extraction on the worker, `finish_open`).
  An embedded child's bundle is `<parent project dir>/projects/<id>.tbaw`;
  its session names its source `<parent source>#<id>`. A child made this
  session has only a project dir and opens from it (`load_project_dir`).
  One that can't be opened (a linked file gone, the wrong project, a lock
  held elsewhere) is "missing": its block paints crossed out and offers
  Relink.
- Saving: an open, dirty embedded child writes its bundle into its
  parent's project dir before the parent is planned (deepest first), so
  the parent's `plan_save` carries the new bytes; a linked child saves to
  its own file.
- Autosave, the dirty flag and close-time teardown over every open project.

Kept out of app.py, which already sequences the root's Open and Save.
"""
from __future__ import annotations

import os

from PySide6.QtWidgets import QMessageBox

from kokoro_gui.daw import library as character_library
from kokoro_gui.daw import templates as template_store
from kokoro_gui.daw.auto_split import (
    auto_split_commands, has_unspoken_text, plan_auto_split_clips, plan_tag_option_warnings, unassigned_text,
)
from kokoro_gui.engine.presets import filter_fx_preset_values
from kokoro_gui.i18n import tr
from kokoro_gui.qt import project as project_io
from kokoro_gui.qt.fx_presets import list_fx_preset_names
from kokoro_gui.qt.open_projects import OpenProject

# `_closed_child_states`: the closed child has text and no clip to speak it
# (`has_unspoken_text`). `nested_state` answers "stale" for it.
UNSPOKEN = "unspoken"
# How many subproject titles a status line names.
MAX_NOTED_TITLES = 3


class ParentStore:
    """A character store over the root document (NP3): `get(library_id)`
    answers from the root's characters whose `library_id` matches, so a
    subproject's characters linked at project scope follow the book's."""

    def __init__(self, document):
        self.document = document

    def get(self, library_id):
        if not library_id:
            return None
        return next((c for c in self.document.characters if c.library_id == library_id), None)


class SubprojectsMixin:
    """Mixed into `QtTTSApp`; expects `root`, `children`, `focus`, `level`,
    `_backend_for`, `_run_project_io` and the rest of the app."""

    # -- the tree ------------------------------------------------------------------

    def parent_of(self, project):
        if project is None or project.parent_id is None:
            return None
        tree = self.parked_tree_of(project)
        if tree is not None:
            if tree.root.project_id == project.parent_id:
                return tree.root
            return tree.children.get(project.parent_id)
        if self.root.project_id == project.parent_id:
            return self.root
        return self.children.get(project.parent_id)

    # -- parked trees (plan 30) ----------------------------------------------------

    def parked_project_list(self) -> list:
        """Every project of every parked tree."""
        return [project for tree in self.parked_projects.values() for project in tree.projects()]

    def parked_tree_of(self, project):
        """The parked tree `project` belongs to, or None (it is open)."""
        for tree in self.parked_projects.values():
            if tree.holds(project):
                return tree
        return None

    def _parked_tree_holding(self, clip):
        """The parked tree whose documents hold `clip` itself, or None."""
        if clip is None:
            return None
        for tree in self.parked_projects.values():
            for project in tree.projects():
                if project.document.get_clip(clip.id) is clip:
                    return tree
        return None

    def _children_of_tree(self, project) -> dict:
        """The `children` dict of the tree `project` is in."""
        tree = self.parked_tree_of(project)
        return tree.children if tree is not None else self.children

    def _root_of_tree(self, project):
        tree = self.parked_tree_of(project)
        return tree.root if tree is not None else self.root

    def depth_of(self, project) -> int:
        depth = 0
        while project is not None and project.parent_id is not None:
            project = self.parent_of(project)
            depth += 1
        return depth

    def chain_of(self, project) -> list:
        """`[root, ..., project]`: the breadcrumb."""
        chain = []
        while project is not None:
            chain.append(project)
            project = self.parent_of(project)
        return list(reversed(chain))

    def source_of(self, project):
        """What `session.json`'s `source_path` names for `project`: the root's
        file, a linked child's file, `<parent source>#<id>` for an embedded
        child (None while the root is Untitled)."""
        if project is None:
            return None
        if project.parent_id is None or (project.path and project.kind == "linked"):
            return project.path
        return project_io.child_source_path(self.source_of(self.parent_of(project)), project.project_id)

    @staticmethod
    def child_id_of(clip):
        child = clip.child if clip is not None and clip.is_nested and isinstance(clip.child, dict) else None
        return project_io.safe_child_id(child.get("id")) if child else None

    def child_project(self, clip):
        child_id = self.child_id_of(clip)
        if not child_id:
            return None
        tree = self._parked_tree_holding(clip) if self.parked_projects else None
        return (tree.children if tree is not None else self.children).get(child_id)

    def is_child_missing(self, clip) -> bool:
        return self.child_id_of(clip) in self._missing_children

    def _parent_file(self, parent):
        """The `.tbaw` a linked path is relative to: the nearest project up
        the chain that has a file of its own."""
        while parent is not None:
            if parent.path:
                return parent.path
            parent = self.parent_of(parent)
        return None

    def child_bundle_path(self, parent, clip):
        """Where the child's bundle is now: in `parent`'s project dir for an
        embedded child, the linked file (relative to the parent's file) for
        a linked one. None when that can't be said."""
        child = clip.child if isinstance(clip.child, dict) else {}
        if child.get("kind") == "linked":
            path = child.get("path")
            if not isinstance(path, str) or not path:
                return None
            if os.path.isabs(path):
                return os.path.normpath(path)
            base = self._parent_file(parent)
            if not base:
                return None
            return os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(base)), path))
        return project_io.embedded_child_path(parent.project_dir, child.get("id"))

    # -- opening a child -----------------------------------------------------------

    def open_child(self, clip, then=None):
        """The child project for nested `clip`, opened if it isn't yet. Returns
        it when it's ready now; when its audio has to be extracted first,
        returns None and calls `then(child)` once it is (`then(None)` on
        failure, with the block marked missing)."""
        existing = self.child_project(clip)
        if existing is not None:
            if then is not None:
                then(existing)
            return existing
        child_id = self.child_id_of(clip)
        parent = self.project_for(clip)
        if child_id is None or parent is None or not parent.project_dir:
            return self._child_failed(clip, tr("The subproject reference is broken."), then)
        kind = (clip.child or {}).get("kind", "embedded")
        bundle = self.child_bundle_path(parent, clip)
        source = bundle if kind == "linked" else project_io.child_source_path(self.source_of(parent), child_id)
        try:
            project_dir = project_io.choose_project_dir(child_id, source)
            lock = project_io.ProjectLock(project_dir).acquire()
        except project_io.ProjectError as e:
            return self._child_failed(clip, str(e), then)

        session = project_io.read_session(project_dir)
        has_document = os.path.isfile(os.path.join(project_dir, project_io.DOCUMENT))
        info = None
        if bundle and os.path.isfile(bundle):
            try:
                info = project_io.inspect_bundle(bundle)
            except project_io.ProjectError as e:
                lock.release()
                return self._child_failed(clip, str(e), then)
            if info.project_id != child_id:
                lock.release()
                return self._child_failed(
                    clip, tr("{file} is project {project_id}, not {child_id}.", file=os.path.basename(bundle),
                             project_id=info.project_id, child_id=child_id), then)

        # The dir is this child's and usable as it is: ahead of the bundle
        # (dirty), made this session (no bundle yet), or a clean extraction
        # of the bundle as it is now.
        if has_document and (info is None or (session and (session.get("dirty")
                                                           or project_io.session_matches_file(session, info)))):
            loaded = project_io.load_project_dir(project_dir, child_id, info.manifest if info else {})
            dirty = bool(session and session.get("dirty"))
            child = self._attach_child(parent, clip, loaded, lock, bundle if kind == "linked" else None, dirty)
            if then is not None:
                then(child)
            return child
        if info is None:
            lock.release()
            what = bundle or tr("the subproject's file")
            return self._child_failed(clip, tr("Couldn't find {what}.", what=what), then)

        project_io.wipe_project_dir(project_dir)
        try:
            project_io.check_free_space(project_io.projects_root(), info.audio_bytes, tr("open the subproject"))
            project_io.extract_small(info, project_dir)
        except (project_io.ProjectError, OSError) as e:
            lock.release()
            return self._child_failed(clip, str(e), then)

        def _finish():
            try:
                loaded = project_io.finish_open(info, project_dir, self._engine_versions(info.manifest),
                                                source_path=source)
            except (OSError, ValueError, KeyError) as e:
                lock.release()
                return self._child_failed(clip, tr("Couldn't read the subproject: {error}", error=e), then)
            child = self._attach_child(parent, clip, loaded, lock, bundle if kind == "linked" else None, False)
            if then is not None:
                then(child)
            return child

        if info.audio_bytes == 0:
            return _finish()

        self._begin_project_io(tr("Opening subproject..."), read_only=False)

        def _work():
            project_io.extract_audio(info, project_dir, progress=self._io_progress(tr("Extracting subproject")))

        def _done(_result, error):
            self._end_project_io(read_only=False)
            if error is not None:
                lock.release()
                self._child_failed(clip, str(error), then)
                return
            _finish()

        self._run_project_io(_work, _done)
        return None

    def _engine_versions(self, manifest: dict) -> dict:
        versions = {}
        for engine_id in [*self._backends, *((manifest or {}).get("engines") or {})]:
            backend = self._backend_for(engine_id)
            if backend is not None:
                versions[backend.id] = backend.engine_version()
        return versions

    def _child_failed(self, clip, message: str, then):
        child_id = self.child_id_of(clip)
        if child_id:
            self._missing_children.add(child_id)
        self.set_status(tr("Subproject unavailable: {message}", message=message), "warning")
        self.refresh_timeline()
        if (clip.child or {}).get("kind") == "linked" and not getattr(self, "_offering_relink", False):
            # NP4: a missing or wrong linked file asks for the right one.
            self._offering_relink = True
            try:
                answer = QMessageBox.question(self, tr("Subproject not found"),
                                              tr("{message}\nFind the subproject's file?", message=message))
                if answer == QMessageBox.StandardButton.Yes:
                    self.relink_subproject_dialog(clip)
            finally:
                self._offering_relink = False
        if then is not None:
            then(self.child_project(clip))
        return self.child_project(clip)

    def _attach_child(self, parent, clip, loaded, lock, path, dirty: bool) -> OpenProject:
        child = OpenProject(
            document=loaded.document, project_dir=loaded.project_dir, project_id=self.child_id_of(clip), lock=lock,
            project_settings=dict(loaded.project_settings or {}), path=path, parent_id=parent.project_id,
            clip_id=clip.id, manifest=dict(loaded.manifest or {}), dirty=dirty,
            kind=(clip.child or {}).get("kind", "embedded"),
        )
        self._children_of_tree(parent)[child.project_id] = child
        self._missing_children.discard(child.project_id)
        self._closed_child_states.pop(child.project_id, None)
        self._install_segment_key_fn(child)
        self._install_nested_state_fn(child)
        self._resolve_child_characters(child)
        for engine_id in self._document_engine_ids(child.document):
            self._ensure_backend_ready(self._backend_for(engine_id))
        # The placeholder shows the child's title as the child names itself.
        title = child.title()
        if parent.document.clip_text(clip) != title:
            parent.document.set_placeholder_text(clip.id, title)
        for notice in loaded.notices:
            self.set_status(notice, "warning")
        return child

    def _resolve_child_characters(self, child) -> None:
        """NP3: a child's linked characters look in the root's characters
        first (project scope), then the global library."""
        report = character_library.resolve_characters(
            child.document, [ParentStore(self._root_of_tree(child).document), self.character_library])
        self.library_missing |= set(report.missing)

    def _install_nested_state_fn(self, project) -> None:
        """`Document.nested_state_fn` for `project`'s document: a nested clip
        is stale unless its child's mixdown is current (NP2)."""
        project.document.nested_state_fn = lambda clip: self.nested_state(clip, project) != "ok"

    # -- subproject mixdown and staleness (NP2) -------------------------------------

    def _closed_child_dir(self, parent, clip):
        """The project dir a not-yet-open child would open into, when one
        exists already (a previous session's)."""
        child_id = self.child_id_of(clip)
        if child_id is None:
            return None
        kind = (clip.child or {}).get("kind", "embedded")
        source = self.child_bundle_path(parent, clip) if kind == "linked" else \
            project_io.child_source_path(self.source_of(parent), child_id)
        try:
            project_dir = project_io.choose_project_dir(child_id, source)
        except project_io.ProjectError:
            return None
        return project_dir if os.path.isfile(os.path.join(project_dir, project_io.DOCUMENT)) else None

    def child_state(self, child) -> str:
        """"ok" when the child has no stale clip and its mixdown was
        rendered from its document as it is now; else "stale". Text that no
        clip speaks is stale whatever the mixdown says: older builds
        rendered it as silence. Cached until the next edit
        (`schedule_save` drops every child's cache)."""
        if child.state_cache is None:
            info = project_io.read_mixdown_info(child.project_dir)
            if child.digest is None:
                child.digest = project_io.project_digest(child.document, child.project_settings, child.project_dir)
            fresh = info is not None and info.get("digest") == child.digest
            child.state_cache = "ok" if (fresh and not child.document.dirty_clips()
                                         and not has_unspoken_text(child.document)) else "stale"
        return child.state_cache

    def nested_state(self, clip, project=None) -> str:
        """"ok", "stale" or "missing" for a nested clip. A child that isn't
        open is "ok" when its project dir from an earlier session holds a
        mixdown of its document as last saved there."""
        if clip is None or not clip.is_nested:
            return "ok"
        child = self.child_project(clip)
        if child is not None:
            return self.child_state(child)
        if self.is_child_missing(clip):
            return "missing"
        state = self._closed_child_state(clip, project)
        return "stale" if state == UNSPOKEN else state

    def _closed_child_state(self, clip, project=None) -> str:
        """`nested_state` of a child that isn't open, or `UNSPOKEN`. A closed
        child's dir can't change until it's opened or rendered, so its
        answer is kept (dropped by `open_child` and teardown)."""
        child_id = self.child_id_of(clip)
        cached = self._closed_child_states.get(child_id)
        if cached is not None:
            return cached
        parent = project or self.project_for(clip)
        project_dir = self._closed_child_dir(parent, clip)
        info = project_io.read_mixdown_info(project_dir)
        session = project_io.read_session(project_dir) if project_dir else None
        if info and self._dir_is_unspoken(project_dir):
            state = UNSPOKEN
        else:
            state = "ok" if (info and session and not session.get("dirty")
                             and info.get("digest") == session.get("saved_digest")) else "stale"
        self._closed_child_states[child_id] = state
        return state

    @staticmethod
    def _dir_is_unspoken(project_dir) -> bool:
        """`has_unspoken_text` of the document in a closed child's dir. A
        document with a generated clip is told by its bytes alone, so only
        one without any is parsed: a quote inside a JSON string is escaped,
        so text can't look like the field."""
        try:
            with open(os.path.join(project_dir, project_io.DOCUMENT), "rb") as f:
                if b'"source": "generated"' in f.read():
                    return False
            return has_unspoken_text(project_io.load_project_dir(project_dir).document)
        except (OSError, ValueError, KeyError, TypeError, project_io.ProjectError):
            return False

    def is_child_unspoken(self, clip, project=None) -> bool:
        """The subproject has text and no clip that speaks it. A closed one
        is only looked into when it has a mixdown."""
        child = self.child_project(clip)
        if child is not None:
            return has_unspoken_text(child.document)
        return not self.is_child_missing(clip) and self._closed_child_state(clip, project) == UNSPOKEN

    def invalidate_child_states(self) -> None:
        for child in self.children.values():
            child.state_cache = None

    def _nested_mixdown_info(self, clip, project=None):
        """The child's `mixdown.json`, or None. A child whose text nobody
        speaks has none to use: what is there is an older build's silence,
        or the audio of clips that were undone."""
        if self.is_child_unspoken(clip, project):
            return None
        child = self.child_project(clip)
        if child is not None:
            project_dir = child.project_dir
        else:
            project_dir = self._closed_child_dir(project or self.project_for(clip), clip)
        return project_io.read_mixdown_info(project_dir)

    def nested_audio_path(self, clip, project=None):
        """The child's mixdown file for a nested clip (the last one rendered,
        current or not, the way a stale clip still plays its old audio), or
        None."""
        info = self._nested_mixdown_info(clip, project)
        return info["file"] if info else None

    def nested_duration_s(self, clip, project=None):
        info = self._nested_mixdown_info(clip, project)
        return info["duration_s"] if info else None

    def nested_estimate_s(self, clip):
        """An unrendered subproject's estimated length: its open document's
        arrangement, so the block is sized by its content rather than its
        title, plus the reading time of its text when no clip speaks it yet.
        None for any other clip, or a child that isn't open."""
        if clip is None or not clip.is_nested:
            return None
        child = self.child_project(clip)
        if child is None:
            return None
        total = self.build_arrangement(child).total_duration_s if child.document.clips else 0.0
        if has_unspoken_text(child.document):
            total += self._unspoken_estimate_s(child)
        return total

    def _unspoken_estimate_s(self, child) -> float:
        """How long the text no clip speaks takes at the pace of the
        character Generate would give it to."""
        from kokoro_gui.daw.arrangement import estimate_duration_s, recorded_chars_per_second

        narrator = self.narrator_for(child)
        try:
            speed = float(((narrator.preset_data if narrator else None) or {}).get("speed") or 1.0)
        except (TypeError, ValueError):
            speed = 1.0
        rate = recorded_chars_per_second(self.backend_for_character(narrator).id)
        return estimate_duration_s(unassigned_text(child.document), speed, rate)

    # -- text nobody speaks (grill PG35) ------------------------------------------

    def narrator_for(self, child):
        """The character that speaks `child`'s untagged text: the book's
        first one as the child has it (by id, then library link, then name),
        else the child's own first, or None when it has none."""
        document = child.document
        book = self._root_of_tree(child).document.characters
        if book:
            first = book[0]
            found = document.get_character(first.id)
            if found is None and first.library_id:
                found = next((c for c in document.characters if c.library_id == first.library_id), None)
            if found is None:
                found = document.get_character_by_name(first.name)
            if found is not None:
                return found
        return document.characters[0] if document.characters else None

    def speak_unspoken_text(self, child) -> bool:
        """Auto-splits a subproject whose text no clip speaks, as one undo
        step: tagged text to its speakers, the rest to `narrator_for`.
        Returns False, with nothing changed, when no character can take any
        of it. Opens no dialog, since the queue runs this; what went
        wrong waits in `take_split_notes`."""
        from kokoro_gui.daw.undo import CompositeCommand, RelaneCommand

        document = child.document
        narrator = self.narrator_for(child)
        triples, unmatched = plan_auto_split_clips(
            document, split_by_paragraph=bool(self.settings.get("auto_split_by_paragraph", False)),
            fallback_character_id=narrator.id if narrator is not None else None)
        commands, missing_fx = auto_split_commands(document, triples, set(list_fx_preset_names(child.project_dir)))
        notes = self._split_notes
        notes["unmatched"].update(unmatched)
        if not commands:
            if child.title() not in notes["titles"]:
                notes["titles"].append(child.title())
            return False
        notes["missing_fx"].update(missing_fx)
        notes["options"].extend(w for w in plan_tag_option_warnings(document) if w not in notes["options"])
        if document.track_layout()["mode"] == "unified":
            # The undo stack only follows a lone command with a relane.
            commands.append(RelaneCommand())
        document.undo_stack.push(CompositeCommand(commands))
        # An older build's silence must not play, or give the block its
        # length, while the new clips generate.
        project_io.remove_mixdown(child.project_dir)
        for project in self.chain_of(child):
            project.state_cache = None
        self._autosave_one(child)
        if child is self.focus and self.editor is not None:
            self.editor.rehighlight()
        self.schedule_save()
        self.refresh_timeline()
        return True

    def take_split_notes(self) -> str:
        """What `speak_unspoken_text` couldn't do since the last call, as one
        status line, or ""."""
        notes, self._split_notes = self._split_notes, new_split_notes()
        parts = []
        if notes["titles"]:
            titles = ", ".join(notes["titles"][:MAX_NOTED_TITLES])
            if len(notes["titles"]) > MAX_NOTED_TITLES:
                titles += ", ..."
            parts.append(tr("No character can speak the text in: {titles}. It stays stale.", titles=titles))
        if notes["unmatched"]:
            parts.append(tr("No character found for: {names}. Those blocks were skipped.",
                            names=", ".join(sorted(notes["unmatched"]))))
        if notes["missing_fx"]:
            parts.append(tr("No FX found for: {names}. Those clips use their character's FX.",
                            names=", ".join(sorted(notes["missing_fx"]))))
        return " ".join([*parts, *notes["options"]])

    def nested_post_config(self, clip, project=None) -> dict:
        """What the parent applies over a child's mixdown: nothing but FX
        the parent set on the nested clip itself. The mixdown already has
        the child's volume, trim, normalize and FX; applying the project's
        again would double them (PHASE_4, Risks)."""
        from kokoro_gui.audio import post
        from kokoro_gui.qt import fx_resolve

        own = fx_resolve.real_preset_name(clip.overrides.get("fx_preset"))
        if not clip.fx_override and not own:
            return {}
        values = {}
        target = project or self.project_for(clip)
        preset = fx_resolve.load_fx_preset_values(self, own, target) if own else None
        if preset:
            values.update(preset)
        if clip.fx_override:
            values.update(filter_fx_preset_values(clip.fx_override))
        values["apply_fx"] = True
        # A convolution impulse response resolves in the parent's dir first.
        values["project_dir"] = getattr(target, "project_dir", None)
        return post.extract_post_config(values)

    def render_subproject(self, child, then=None) -> bool:
        """Renders `child`'s mixdown on the worker (the same `mixdown()`
        Export runs, its own subprojects as their mixdowns). Refused while
        the child has stale clips, or text no clip speaks (it would be
        silence). `then(ok)` runs on the GUI thread."""
        from kokoro_gui.daw.mixdown import mixdown

        if child is None or child.parent_id is None:
            return False
        if [c for c in child.document.dirty_clips() if not c.is_nested]:
            self.set_status(tr("{title} has clips to generate first.", title=child.title()), "warning")
            return False
        if has_unspoken_text(child.document):
            self.set_status(tr("{title} has text to generate first.", title=child.title()), "warning")
            return False
        self._autosave_one(child)
        digest = child.digest
        arrangement = self.build_arrangement(child)
        post_configs = {p.clip.id: self.post_config_for_clip(p.clip, child) for p in arrangement.placed}
        nested_paths = {p.clip.id: self.nested_audio_path(p.clip, child)
                        for p in arrangement.placed if p.clip.is_nested}
        rate = self.project_sample_rate()
        fmt = project_io.bundle_options(child.project_settings)["audio_format"]
        target = project_io.mixdown_file(child.project_dir, fmt)
        tmp = os.path.join(child.project_dir, f"{project_io.MIXDOWN}.tmp.{fmt}")
        document = child.document
        self._begin_project_io(tr("Exporting {title}...", title=child.title()), read_only=False)

        def _work():
            result = mixdown(document, tmp, fmt, rate, arrangement=arrangement,
                             post_config_for_clip=lambda clip: post_configs.get(clip.id),
                             nested_audio_path=lambda clip: nested_paths.get(clip.id))
            os.replace(tmp, target)
            return result

        def _done(result, error):
            self._end_project_io(read_only=False)
            if error is not None:
                self.set_status(tr("Exporting {title} failed: {error}", title=child.title(), error=error), "error")
                if then is not None:
                    then(False)
                return
            project_io.write_mixdown_info(child.project_dir, target, digest, result.duration_s, rate)
            child.mixdown_path, child.mixdown_digest = target, digest
            child.state_cache = None
            self.set_status(tr("Exported {title}.", title=child.title()), "success")
            parent = self.parent_of(child)
            if parent is not None and parent.parent_id is not None:
                self._outdate_mixdown(parent)
            if self.editor is not None:
                self.editor.rehighlight()
            self.refresh_timeline()
            if then is not None:
                then(True)

        self._run_project_io(_work, _done)
        return True

    @staticmethod
    def _outdate_mixdown(project) -> None:
        """A subproject inside `project` was rendered, so `project`'s own
        mixdown holds the old audio of it (or silence). Its document didn't
        change, so the digest it was rendered from is blanked: it keeps
        playing and reads as stale until it is rendered again."""
        info = project_io.read_mixdown_info(project.project_dir)
        if info is not None and info.get("digest"):
            try:
                project_io.write_mixdown_info(project.project_dir, info["file"], "", info["duration_s"],
                                              info.get("sample_rate") or 0)
            except OSError:
                pass
            project.mixdown_digest = None
        project.state_cache = None

    def generate_subproject(self, clip, then=None) -> None:
        """A stale nested clip's play button: queues the child (open it, give
        text nobody speaks to a character, generate its stale clips, then
        render its mixdown: NP2, PG35). `then(ok)`
        runs on the GUI thread when that item ends."""
        self.enqueue_subproject(clip, then=then)

    def generate_stale_subprojects(self, project) -> int:
        """Queues every stale nested clip of `project`'s document."""
        stale = [c for c in project.document.nested_clips() if self.nested_state(c, project) == "stale"]
        for clip in stale:
            self.enqueue_subproject(clip, project)
        return len(stale)

    def _after_project_generated(self, project) -> None:
        """A generate finished in `project`: a child with nothing stale left
        renders its mixdown (the queue's own step, or on its own)."""
        if project.parent_id is None:
            return
        project.state_cache = None
        waiting = self._pending_render_after_generate.pop(project.project_id, None)
        if [c for c in project.document.dirty_clips() if not c.is_nested]:
            if waiting is not None:
                waiting(False)
            return
        if not self.render_subproject(project, then=waiting) and waiting is not None:
            waiting(False)

    # -- focus: what the transcript, Settings and FX docks show (NP1) --------------

    def scope_text(self):
        """"Subproject: <title>" while the docks show a subproject the
        timeline isn't in, else None."""
        if self.focus is self.level:
            return None
        return tr("Subproject: {title}", title=self.focus.title())

    def set_focus(self, project) -> None:
        """Points the transcript, Settings and Audio FX docks at `project`'s
        document. Undo follows (each document has its own stack)."""
        if project is None or project is self.focus:
            return
        self.focus = project
        self.selection.project_id = project.project_id
        self._refresh_focus_docks()

    def _refresh_focus_docks(self) -> None:
        self._focus_switching = True
        try:
            editor = self.editor
            if editor is not None:
                editor._updating_from_model = True
                try:
                    editor.rebind_document()
                finally:
                    editor._updating_from_model = False
            for backend in list(self._backends.values()):
                backend.on_project_opened(self.project_dir, self._engine_meta(backend.id))
            if self.transcript_dock is not None:
                self.transcript_dock.refresh_character_choices()
                self.transcript_dock.refresh_scope()
            if self.settings_dock is not None:
                self.settings_dock._build_for_selection()
            if self.fx_dock is not None:
                self.fx_dock.refresh_for_selection()
            self._on_active_backend_maybe_changed(force=True)
        finally:
            self._focus_switching = False

    def _on_selection_for_focus(self) -> None:
        """NP1: selecting a nested block (in the timeline, or its placeholder
        line in the transcript) points the docks at its child, opening it
        the first time; selecting another clip points them at the clip's
        own project; a lane label at the level. A text range or an empty
        selection leaves the focus where it is, so editing inside a
        subproject stays there."""
        if getattr(self, "_focus_switching", False):
            return
        selection = self.selection
        if selection.kind == "clip":
            owner = self.project_of_clip_id(selection.selected_clip_id)
            if owner is None:
                return
            selection.project_id = owner.project_id
            clip = owner.document.get_clip(selection.selected_clip_id)
            if clip is not None and clip.is_nested:
                self.note_nested_selected(clip.id)
                if self.is_child_missing(clip) and self.child_project(clip) is None:
                    self.set_focus(owner)
                    return
                self.open_child(clip, then=lambda child: self.set_focus(child or owner))
                return
            self.set_focus(owner)
        elif selection.kind == "character":
            selection.project_id = self.level.project_id
            self.set_focus(self.level)

    def rename_subproject(self, child, title: str) -> None:
        """Sets a subproject's title (`project_settings["title"]`, in its
        own `project.json`) and rewrites its placeholder line in the parent."""
        title = (title or "").strip()
        if child is None or child.parent_id is None or not title or title == child.title():
            return
        child.project_settings["title"] = title
        parent = self.parent_of(child)
        if parent is not None and child.clip_id:
            parent.document.set_placeholder_text(child.clip_id, child.title())
            if parent is self.focus and self.editor is not None:
                self.editor.load_text(parent.document.text)
        if self.transcript_dock is not None:
            self.transcript_dock.refresh_scope()
        self.schedule_save()
        self.refresh_timeline()

    def on_subproject_action(self, clip_id: str, action: str) -> None:
        """A nested block's context menu (or double-click, "enter")."""
        project = self.project_of_clip_id(clip_id)
        clip = project.document.get_clip(clip_id) if project is not None else None
        if clip is None or not clip.is_nested:
            return
        if action == "render":
            self.generate_subproject(clip)
        elif action == "enter":
            self.enter_subproject(clip)
        elif action == "relink":
            self.relink_subproject_dialog(clip)
        elif action == "detach":
            self.detach_subproject_dialog(clip)
        elif action == "embed":
            self.embed_subproject(clip)
        elif action == "remove":
            self.remove_subproject(clip)

    # -- level: what the timeline and transport show (NP5) --------------------------

    def set_level(self, project) -> None:
        """The timeline and transport show `project`; the docks follow.
        The breadcrumb is `chain_of(level)`."""
        if project is None:
            return
        if project is self.level and project is self.focus:
            return
        self.transport.stop()
        self.level = project
        self._focus_switching = True
        try:
            self.selection.clear()
        finally:
            self._focus_switching = False
        self._set_focus_forced(project)
        if self.timeline_dock is not None:
            self.timeline_dock.refresh_breadcrumb()
        self.refresh_timeline()
        self._rebuild_transport_schedule()

    def _set_focus_forced(self, project) -> None:
        self.focus = project
        self.selection.project_id = project.project_id
        self._refresh_focus_docks()

    def enter_subproject(self, clip) -> None:
        """Double-click on a nested block or its placeholder: the timeline
        shows the child (opened if needed)."""
        self.open_child(clip, then=lambda child: self.set_level(child) if child is not None else None)

    def note_nested_selected(self, clip_id) -> None:
        import time

        self._last_nested_selected = (clip_id, time.monotonic())

    def enter_recently_selected_subproject(self, window_s: float = 0.8) -> bool:
        """The transcript's double-click on a placeholder line: its first
        click already put the child in the docks; the second enters it."""
        import time

        last = getattr(self, "_last_nested_selected", None)
        if not last or time.monotonic() - last[1] > window_s:
            return False
        project = self.project_of_clip_id(last[0])
        clip = project.document.get_clip(last[0]) if project is not None else None
        if clip is None or not clip.is_nested:
            return False
        self._last_nested_selected = None
        self.enter_subproject(clip)
        return True

    # -- linked children, relink, detach, embed, remove (NP4) ---------------------

    def _linked_path_for(self, parent, file_path: str) -> str:
        """`file_path` as `Clip.child["path"]`: relative to the parent's
        file when there is one on the same drive, else absolute."""
        file_path = os.path.abspath(file_path)
        base = self._parent_file(parent)
        if base:
            base_dir = os.path.dirname(os.path.abspath(base))
            if os.path.splitdrive(base_dir)[0].lower() == os.path.splitdrive(file_path)[0].lower():
                return os.path.relpath(file_path, base_dir).replace("\\", "/")
        return file_path

    def add_subproject(self, path: str, position: int | None = None):
        """File > Add Subproject...: links an existing `.tbaw` into the focus
        project as a nested clip (NP4: "add an existing project" links).
        Returns the child, or None when refused."""
        from kokoro_gui.daw.models import _new_id
        from kokoro_gui.daw.undo import ReplaceWithNestedCommand

        parent = self.focus
        try:
            info = project_io.inspect_bundle(path)
        except project_io.ProjectError as e:
            QMessageBox.warning(self, tr("Add subproject"), str(e))
            return None
        tree_ids = {p.project_id for p in self.open_projects()}
        tree_ids |= {self.child_id_of(c) for p in self.open_projects() for c in p.document.nested_clips()}
        if info.project_id in tree_ids:
            QMessageBox.warning(self, tr("Add subproject"),
                                tr("{file} (project {project_id}) is already in this project.",
                                   file=os.path.basename(path), project_id=info.project_id))
            return None
        document = parent.document
        position = len(document.text) if position is None else max(0, min(int(position), len(document.text)))
        loaded = project_io.load_project(path)
        title = project_io.display_title(loaded.project_settings if loaded else {}, path, "Subproject")
        child_ref = {"kind": "linked", "id": info.project_id, "path": self._linked_path_for(parent, path)}
        clip_id = _new_id()
        document.undo_stack.push(ReplaceWithNestedCommand(position, position, child_ref, title, clip_id))
        if parent is self.focus and self.editor is not None:
            self.editor.load_text(document.text)
        clip = document.get_clip(clip_id)
        child = self.open_child(clip)
        self.wait_for_project_io()
        child = child or self.child_project(clip)
        self.on_characters_changed()
        return child

    def add_subproject_dialog(self):
        from PySide6.QtWidgets import QFileDialog

        path, _ = QFileDialog.getOpenFileName(self, tr("Add subproject"), "", tr("KokoroGUI project (*.tbaw)"))
        if path:
            editor = self.editor
            position = None
            if editor is not None:
                cursor = editor.textCursor()
                position = cursor.block().position() + cursor.block().length() - 1
            return self.add_subproject(path, position)
        return None

    def relink_subproject(self, clip, path: str) -> bool:
        """Points a nested clip at `path`, refused unless the file's
        `project_id` is the one the clip names."""
        from kokoro_gui.daw.undo import SetFieldCommand

        child_id = self.child_id_of(clip)
        try:
            info = project_io.inspect_bundle(path)
        except project_io.ProjectError as e:
            QMessageBox.warning(self, tr("Relink"), str(e))
            return False
        if info.project_id != child_id:
            QMessageBox.warning(self, tr("Relink"), tr("{file} is project {project_id}; "
                                                   "this subproject is {child_id}.", file=os.path.basename(path),
                                                   project_id=info.project_id, child_id=child_id))
            return False
        parent = self.project_for(clip)
        new_child = dict(clip.child or {})
        new_child.update({"kind": "linked", "path": self._linked_path_for(parent, path)})
        parent.document.undo_stack.push(SetFieldCommand("clip", clip.id, "child", new_child))
        self._missing_children.discard(child_id)
        self.open_child(clip)
        self.wait_for_project_io()
        self.refresh_timeline()
        return True

    def relink_subproject_dialog(self, clip) -> bool:
        from PySide6.QtWidgets import QFileDialog

        path, _ = QFileDialog.getOpenFileName(self, tr("Relink subproject"), "", tr("KokoroGUI project (*.tbaw)"))
        return bool(path) and self.relink_subproject(clip, path)

    def _write_child_bundle(self, child, target: str) -> None:
        """Writes `child`'s bundle to `target` now (on this thread) and
        records it in the child's session."""
        plan, _warnings = project_io.plan_save(
            child.document, child.project_settings, target, child.project_dir, child.project_id,
            self._backend_for, self._fx_presets_dir(), project_io.read_session(child.project_dir), child.manifest,
        )
        import kokoro_gui.engines.registry as engine_registry

        result = project_io.write_bundle(plan, list(engine_registry.list_engines()))
        return plan, result

    @staticmethod
    def _fx_presets_dir() -> str:
        import kokoro_gui.qt.app as qt_app_module

        return qt_app_module.FX_PRESETS_DIR

    def detach_subproject(self, clip, path: str) -> bool:
        """Detach to file...: the embedded child is written to `path` and the
        clip links to it from now on (an undoable parent edit). The child's
        project dir stays where it is (it's keyed by id)."""
        from kokoro_gui.daw.undo import SetFieldCommand

        child = self.child_project(clip) or self.open_child(clip)
        self.wait_for_project_io()
        child = child or self.child_project(clip)
        if child is None:
            return False
        path = os.path.abspath(project_io.bundle_path_for(path))
        self._autosave_one(child)
        plan, result = self._write_child_bundle(child, path)
        project_io.record_save(child.project_dir, path, result)
        child.kind, child.path, child.dirty, child.manifest = "linked", path, False, dict(plan.manifest)
        parent = self.project_for(clip)
        new_child = {"kind": "linked", "id": child.project_id, "path": self._linked_path_for(parent, path)}
        parent.document.undo_stack.push(SetFieldCommand("clip", clip.id, "child", new_child))
        self.schedule_save()
        self.refresh_timeline()
        self.set_status(tr("{title} is now {file}.", title=child.title(), file=os.path.basename(path)))
        return True

    def detach_subproject_dialog(self, clip) -> bool:
        from PySide6.QtWidgets import QFileDialog

        path, _ = QFileDialog.getSaveFileName(self, tr("Detach subproject to"), "", tr("KokoroGUI project (*.tbaw)"))
        return bool(path) and self.detach_subproject(clip, path)

    def embed_subproject(self, clip) -> bool:
        """Embed: the linked child's bundle is copied into the parent (its
        project dir's `projects/`) and the clip embeds it from now on."""
        from kokoro_gui.daw.undo import SetFieldCommand

        child = self.child_project(clip) or self.open_child(clip)
        self.wait_for_project_io()
        child = child or self.child_project(clip)
        if child is None:
            return False
        parent = self.project_for(clip)
        target = project_io.embedded_child_path(parent.project_dir, child.project_id)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        self._autosave_one(child)
        plan, result = self._write_child_bundle(child, target)
        new_child = {"kind": "embedded", "id": child.project_id}
        parent.document.undo_stack.push(SetFieldCommand("clip", clip.id, "child", new_child))
        child.kind, child.path, child.manifest = "embedded", None, dict(plan.manifest)
        project_io.record_save(child.project_dir, target, result, source_path=self.source_of(child))
        child.dirty = False
        self.schedule_save()
        self.refresh_timeline()
        self.set_status(tr("{child} is embedded in {parent}.", child=child.title(), parent=parent.title()))
        return True

    def remove_subproject(self, clip) -> bool:
        """Remove: the placeholder line (and with it the nested clip) leaves
        the parent, one undo step. An open child is put away, its dir left
        for close-time eviction."""
        from kokoro_gui.daw.undo import TextEditCommand

        parent = self.project_for(clip)
        extent = parent.document.clip_extent(clip.id)
        if extent is None:
            return False
        child = self.child_project(clip)
        if child is not None:
            if child is self.level or self.level in self._descendants_of(child):
                self.set_level(parent)
            if self.focus is child:
                self._set_focus_forced(parent)
            self._autosave_one(child)
            for gone in [*self._descendants_of(child), child]:
                if gone.lock is not None:
                    gone.lock.release()
                    gone.lock = None
                self.children.pop(gone.project_id, None)
        start, end = extent
        text = parent.document.text
        parent.document.undo_stack.push(TextEditCommand(start, end - start, 0, text[:start] + text[end:]))
        if parent is self.focus and self.editor is not None:
            self.editor.load_text(parent.document.text)
        self.schedule_save()
        self.refresh_timeline()
        return True

    def _descendants_of(self, project) -> list:
        out = []
        for child in self.children.values():
            parent = self.parent_of(child)
            while parent is not None:
                if parent is project:
                    out.append(child)
                    break
                parent = self.parent_of(parent)
        return out

    def _rebase_linked_paths(self, new_root_path: str) -> None:
        """Save As moved the root: every linked path relative to it is
        rewritten for the new location (the files didn't move)."""
        old_root_path = self.root.path
        for project in self.open_projects():
            # Only paths relative to the root's file; a linked child's own
            # links are relative to that child's file, which didn't move.
            if self._parent_file(project) != old_root_path:
                continue
            for clip in project.document.nested_clips():
                child = clip.child or {}
                if child.get("kind") != "linked" or not child.get("path"):
                    continue
                absolute = self.child_bundle_path(project, clip)
                if not absolute:
                    continue
                base_dir = os.path.dirname(os.path.abspath(new_root_path))
                if os.path.splitdrive(base_dir)[0].lower() == os.path.splitdrive(absolute)[0].lower():
                    child["path"] = os.path.relpath(absolute, base_dir).replace("\\", "/")
                else:
                    child["path"] = absolute

    # -- making a child -----------------------------------------------------------

    def _next_subproject_title(self, document) -> str:
        titles = {document.clip_text(c) for c in document.nested_clips()}
        n = len(titles) + 1
        while f"Subproject {n}" in titles:
            n += 1
        return f"Subproject {n}"

    def _seed_child_characters(self, source_document, moved_clips) -> list:
        """NP3: a new child starts with the merged view: every root character
        linked at project scope (a root-local one gets a project-scope
        `library_id` minted first), every global entry not already there,
        and any other character a moved clip uses. Records keep the root's
        ids, so moved clips' `character_id`s still resolve."""
        import copy

        root_doc = self.root.document
        characters = []
        for character in root_doc.characters:
            if not character.library_id:
                character.library_id = character_library.new_project_scope_id()
            characters.append(copy.deepcopy(character))
        present = {c.library_id for c in characters}
        for entry in self.character_library.list():
            if entry.library_id not in present:
                characters.append(character_library.linked_copy(entry))
                present.add(entry.library_id)
        ids = {c.id for c in characters}
        for clip in moved_clips:
            character = source_document.get_character(clip.character_id)
            if character is not None and character.id not in ids:
                characters.append(copy.deepcopy(character))
                ids.add(character.id)
        return characters

    def new_subproject(self, start: int | None = None, end: int | None = None, title: str | None = None):
        """File > New Subproject: a new embedded child of the focus project.
        With a range, the text in it (widened to whole clips) and its clips
        move into the child, their audio copied along, and a placeholder
        line for the child takes its place; without one, an empty child's
        placeholder goes in at `start` (default: the end). One undo step on
        the parent. Returns the child `OpenProject`, or None."""
        import copy
        import shutil

        from kokoro_gui.daw import markers as marker_ops
        from kokoro_gui.daw.models import Document, _new_id
        from kokoro_gui.daw.undo import ReplaceWithNestedCommand

        parent = self.focus
        if not parent.project_dir:
            return None
        document = parent.document
        text_len = len(document.text)
        if start is None:
            start = text_len
        start = max(0, min(int(start), text_len))
        end = start if end is None else max(start, min(int(end), text_len))
        if end > start:
            if document.overlaps_nested(start, end):
                self.set_status(tr("A selection holding a subproject can't become one."), "warning")
                return None
            start, end = _snap_to_clips(document, start, end)
        moved = _moved_clips(document, start, end) if end > start else []
        title = (title or "").strip() or self._next_subproject_title(document)

        project_dir, child_id = project_io.create_project_dir()
        try:
            lock = project_io.ProjectLock(project_dir).acquire()
        except project_io.ProjectLockedError as e:
            self.set_status(str(e), "error")
            return None

        # The child's document: the moved runs (tags kept) and clips, the
        # tracks they sit on, the merged characters, the parent's pacing.
        runs = []
        pos = 0
        for run in document.runs:
            r_start, r_end = pos, pos + len(run.text)
            pos = r_end
            lo, hi = max(r_start, start), min(r_end, end)
            if hi > lo:
                piece = copy.deepcopy(run)
                piece.text = run.text[lo - r_start:hi - r_start]
                runs.append(piece)
        clips = [copy.deepcopy(c) for c in moved]
        track_ids = {c.track_id for c in clips if c.track_id}
        tracks = [copy.deepcopy(t) for t in document.tracks if t.id in track_ids]
        settings = {k: copy.deepcopy(v) for k, v in document.settings.items() if k != marker_ops.MARKERS_KEY}
        child_document = Document(runs=runs, clips=clips, tracks=tracks,
                                  characters=self._seed_child_characters(document, moved), settings=settings)
        child_document._normalize_runs()
        _copy_imported_audio(child_document, project_dir, parent.project_dir)
        generated = os.path.join(project_dir, *project_io.AUDIO_GENERATED.split("/"))
        os.makedirs(generated, exist_ok=True)
        for clip in child_document.clips:
            if clip.source == "imported":
                continue  # its audio is under audio/imported/, copied above
            for segments in (clip.segments, *clip.takes.values()):
                for segment in segments:
                    if segment.audio_path and os.path.isfile(segment.audio_path):
                        target = os.path.join(generated, os.path.basename(segment.audio_path))
                        if not os.path.exists(target):
                            shutil.copyfile(segment.audio_path, target)
                        segment.audio_path = os.path.abspath(target)

        child_settings = {"title": title}
        project_io.autosave_to_dir(child_document, child_settings, project_dir)
        project_io.write_session(project_dir, {
            "source_path": project_io.child_source_path(self.source_of(parent), child_id),
            "zip_size": None, "zip_mtime": None, "saved_digest": None, "dirty": True, "asset_index": {},
        })

        clip_id = _new_id()
        child_ref = {"kind": "embedded", "id": child_id}
        document.undo_stack.push(ReplaceWithNestedCommand(start, end, child_ref, title, clip_id))
        clip = document.get_clip(clip_id)
        loaded = project_io.load_project_dir(project_dir, child_id, {})
        child = self._attach_child(parent, clip, loaded, lock, None, True)
        if parent is self.focus and self.editor is not None:
            self.editor.load_text(document.text)
        self.on_characters_changed()
        self.set_status(tr("New subproject: {title}.", title=title))
        # Queued work for the moved clips follows them into the child.
        self.requeue_moved_clips(parent, child, [c.id for c in moved])
        return child

    def new_subproject_from_selection(self):
        """The File menu's New Subproject: the transcript's selection (or an
        empty child at the caret's paragraph end when nothing is selected).
        Works while a generate runs; a project IO or an export refuses it."""
        if self.is_io_busy():
            QMessageBox.warning(self, tr("Busy"), tr("Finish or cancel the current job first."))
            return None
        editor = self.editor
        if editor is None:
            return self.new_subproject()
        cursor = editor.textCursor()
        if cursor.hasSelection():
            return self.new_subproject(cursor.selectionStart(), cursor.selectionEnd())
        return self.new_subproject(cursor.block().position() + cursor.block().length() - 1)

    def _add_sections(self, sections) -> list:
        """One subproject per `(title, text)` at the end of the root document,
        a blank line between them. A section with no text stays empty; a
        title left empty gets the next "Subproject N". Returns the children."""
        made = []
        document = self.root.document
        for index, (title, text) in enumerate(sections):
            if index:
                document.replace_text(len(document.text), 0, 2, document.text + "\n\n")
            child = self.new_subproject(len(document.text), title=title or None)
            if child is None:
                continue
            if text:
                child.document.set_plain_text(text)
                self._autosave_one(child)
            made.append(child)
        if self.editor is not None:
            self.editor.load_text(document.text)
        self.refresh_timeline()
        return made

    def new_from_sections(self, sections) -> list:
        """New from eBook, one subproject per chapter (NP8): a new project
        whose text is one placeholder line per `(title, text)` section, a
        blank line between them, each an embedded subproject holding that
        chapter's text. Returns the children. Runs after the current
        project is put away (the close prompt may cancel it: then [])."""
        made = []

        def _build():
            made.extend(self._add_sections(sections))
            self.set_status(tr("New project with {count} subproject(s). Save As to name it.", count=len(made)))

        self.new_project(then=_build)
        return made

    # -- templates and credits (plan 25) -------------------------------------------

    def subproject_text(self, parent, clip):
        """The text of the subproject `clip` stands for in `parent`, read
        without opening it when it is closed, or None when it can't be read
        or holds subprojects of its own (a section keeps plain text only)."""
        child = self.child_project(clip)
        document = child.document if child is not None else None
        if document is None:
            project_dir = self._closed_child_dir(parent, clip)
            try:
                if project_dir:
                    document = project_io.load_project_dir(project_dir, self.child_id_of(clip)).document
                else:
                    path = self.child_bundle_path(parent, clip)
                    loaded = project_io.load_project(path) if path and os.path.isfile(path) else None
                    document = loaded.document if loaded is not None else None
            except (OSError, ValueError, KeyError, project_io.ProjectError):
                document = None
        if document is None or document.nested_clips():
            return None
        return document.text

    def template_sections(self) -> list:
        """`[(title, text_or_None)]` for the root project's subprojects, in
        text order."""
        parent = self.root
        document = parent.document
        extents = document.index().extents
        clips = sorted(document.nested_clips(), key=lambda c: extents.get(c.id, (0, 0))[0])
        return [(document.clip_text(clip), self.subproject_text(parent, clip)) for clip in clips]

    def save_as_template_dialog(self):
        """File > Save as Template...: asks for a name and which subprojects
        keep their text, then writes the template. Returns the file stem or
        None."""
        from kokoro_gui.qt.template_dialogs import SaveTemplateDialog

        # Reads the project and writes a JSON file: fine beside a generate.
        if self.is_io_busy():
            QMessageBox.warning(self, tr("Busy"), tr("Finish or cancel the current job first."))
            return None
        title = self.root.title()
        dialog = SaveTemplateDialog(self, "" if title == "Untitled" else title, self.template_sections())
        if dialog.exec() != dialog.DialogCode.Accepted:
            return None
        name, rows = dialog.values()
        return self.save_as_template(name, rows)

    def save_as_template(self, name: str, rows) -> str | None:
        """Writes the root project's settings, its library characters and
        `rows` (`[(title, kept_text)]`) as template `name`. Asks before
        replacing one."""
        stem = template_store.safe_name(name)
        if stem is None:
            self.set_status(tr("That name can't be used for a template."), "warning")
            return None
        if template_store.load_template(stem) is not None:
            answer = QMessageBox.question(self, tr("Replace template"),
                                          tr("A template named \"{stem}\" exists. Replace it?", stem=stem))
            if answer != QMessageBox.StandardButton.Yes:
                return None
        document = self.root.document
        library_ids = [c.library_id for c in document.characters
                       if c.library_id and not character_library.is_project_scope_id(c.library_id)]
        try:
            saved = template_store.save_template(name, document.settings, library_ids, rows)
        except OSError as e:
            self.set_status(tr("Couldn't save the template: {error}", error=e), "error")
            return None
        self.set_status(tr("Saved template {saved}.", saved=saved))
        return saved

    def new_from_template_dialog(self):
        """File > New from Template... and the welcome dialog's button."""
        from kokoro_gui.qt.template_dialogs import NewFromTemplateDialog

        # A running queue goes on in the background, as for New (plan 30).
        if self.is_busy() and not (self.is_generating() and self.can_park_generation()):
            QMessageBox.warning(self, tr("Busy"), tr("Finish or cancel the current job first."))
            return []
        dialog = NewFromTemplateDialog(self)
        if dialog.exec() != dialog.DialogCode.Accepted:
            return []
        template = dialog.selected()
        return self.new_from_template(template) if template is not None else []

    def new_from_template(self, template) -> list:
        """A new project shaped by `template`: its settings on the root
        document (before the subprojects exist, so they copy them), its
        library characters linked, and one subproject per section with the
        text the template kept. Returns the children, or [] when the close
        prompt cancels."""
        from kokoro_gui.daw.undo import SetFieldCommand

        made = []

        def _build():
            document = self.root.document
            for key, value in template.settings.items():
                document.undo_stack.push(SetFieldCommand("document", None, "settings", value, key=key))
            linked = {c.library_id for c in document.characters if c.library_id}
            added = False
            for library_id in template.characters:
                entry = self.character_library.get(library_id) if library_id not in linked else None
                if entry is not None:
                    document.characters.append(character_library.linked_copy(entry))
                    linked.add(library_id)
                    added = True
            if added:
                self.on_characters_changed()
            made.extend(self._add_sections([(s.title, s.text) for s in template.sections]))
            self.set_status(tr("New project from template {name} with {count} subproject(s). "
                               "Save As to name it.", name=template.name, count=len(made)))

        self.new_project(then=_build)
        return made

    def add_credits_dialog(self):
        """File > Add Credits...: the form, filled from what the project
        remembers (`project_settings["credits"]`), then `add_credits`."""
        import datetime

        from kokoro_gui.qt.template_dialogs import CreditsDialog

        # New subprojects at the ends, like New Subproject: fine beside a generate.
        if self.is_io_busy():
            QMessageBox.warning(self, tr("Busy"), tr("Finish or cancel the current job first."))
            return []
        fields = template_store.clean_credit_fields(self.project_settings.get("credits"))
        if not fields["year"]:
            fields["year"] = str(datetime.date.today().year)
        if not fields["title"]:
            title = self.focus.title()
            fields["title"] = "" if title in ("Untitled", "Subproject") else title
        dialog = CreditsDialog(self, fields)
        if dialog.exec() != dialog.DialogCode.Accepted:
            return []
        return self.add_credits(dialog.values())

    def add_credits(self, fields) -> list:
        """Adds an "Opening Credits" subproject at the start and a "Closing
        Credits" one at the end of the focus project, each holding the text
        `credit_texts` makes. A subproject of that title that exists already
        gets the new text instead of a twin. An opening with nothing to say
        (no title, author or narrator) is skipped. Returns the children."""
        from kokoro_gui.daw.undo import InsertUntaggedCommand, TextEditCommand

        parent = self.focus
        if parent is None or not parent.project_dir:
            return []
        fields = template_store.clean_credit_fields(fields)
        self.project_settings["credits"] = fields
        self.schedule_save()
        opening, closing = template_store.credit_texts(fields)
        document = parent.document
        made = []

        def _fill(child, text):
            if child is None or child.document.text == text:
                return
            old = child.document.text
            child.document.undo_stack.push(TextEditCommand(0, len(old), len(text), text))
            self._autosave_one(child)
            if child is self.focus and self.editor is not None:
                self.editor.load_text(child.document.text)
            made.append(child)

        for title, text, at_start in ((template_store.OPENING_TITLE, opening, True),
                                      (template_store.CLOSING_TITLE, closing, False)):
            if not text:
                continue
            clip = next((c for c in document.nested_clips() if document.clip_text(c) == title), None)
            if clip is not None:
                self.open_child(clip, then=lambda child, text=text: _fill(child, text))
                continue
            body = document.text
            if at_start:
                pad = 2 - (len(body) - len(body.lstrip("\n"))) if body else 0
                if pad > 0:
                    document.undo_stack.push(InsertUntaggedCommand(0, "\n" * pad))
                child = self.new_subproject(0, title=title)
            else:
                pad = 2 - (len(body) - len(body.rstrip("\n"))) if body else 0
                if pad > 0:
                    document.undo_stack.push(InsertUntaggedCommand(len(body), "\n" * pad))
                child = self.new_subproject(len(document.text), title=title)
            _fill(child, text)
        if self.editor is not None and parent is self.focus:
            self.editor.load_text(document.text)
        self.refresh_timeline()
        self.set_status(tr("Credits added.") if made else tr("Credits are up to date."))
        return made

    def new_from_ebook(self, path: str, per_chapter: bool = True) -> list:
        """The welcome dialog's New from text: reads the book (`import_book`)
        and opens the import wizard with the two new-project destinations,
        starting on "one subproject per section" when `per_chapter`, else on
        "one transcript". A book with one section only offers the
        transcript. The read runs on a worker thread, so this returns `[]` at
        once and the project is built when the wizard is accepted; tests
        call `wait_for_text_import`."""
        from kokoro_gui.qt.import_dialog import TARGET_SECTIONS, TARGET_TRANSCRIPT

        self.import_book(path, targets=(TARGET_SECTIONS, TARGET_TRANSCRIPT),
                         default_target=TARGET_SECTIONS if per_chapter else TARGET_TRANSCRIPT)
        return []

    # -- autosave, dirty, save ------------------------------------------------------

    def open_projects(self) -> list:
        return [self.root, *self.children.values()]

    def any_project_dirty(self) -> bool:
        return any(p.dirty for p in self.open_projects())

    def _autosave_one(self, project) -> None:
        if not project.project_dir:
            return
        try:
            digest = project_io.autosave_to_dir(project.document, project.project_settings, project.project_dir)
        except Exception as e:  # noqa: BLE001 - autosave must never crash the UI
            self.set_status(tr("Autosave failed: {error}", error=e), "error")
            return
        if digest != project.digest:
            project.digest = digest
            project.state_cache = None
        session = project_io.read_session(project.project_dir) or {}
        dirty = digest != session.get("saved_digest")
        if bool(session.get("dirty")) != dirty:
            session["dirty"] = dirty
            try:
                project_io.write_session(project.project_dir, session)
            except OSError as e:
                self.set_status(tr("Autosave failed: {error}", error=e), "error")
        project.dirty = dirty

    def _children_to_save(self) -> list:
        """Open children whose bundle is out of date, deepest first, so a
        parent's bundle is written after every child it carries."""
        out = []
        for child in self.children.values():
            parent = self.parent_of(child)
            if parent is None:
                continue
            target = child.path if child.kind == "linked" else \
                project_io.embedded_child_path(parent.project_dir, child.project_id)
            if not target:
                continue
            if child.dirty or not os.path.isfile(target):
                out.append((child, target))
        out.sort(key=lambda pair: self.depth_of(pair[0]), reverse=True)
        return out

    def _plan_child_saves(self, fx_presets_dir: str) -> tuple:
        """`([(child, plan, source), ...], warnings)` on the GUI thread."""
        plans = []
        warnings = []
        to_save = self._children_to_save()
        # A child's clips render with the project-scope FX too, so its bundle
        # carries the impulse response those name.
        fx_dock = getattr(self, "fx_dock", None)
        project_fx = fx_dock.project_fx_state() if fx_dock is not None else None
        for child, target in to_save:
            pending = {c.project_id for c, _t in to_save if c.parent_id == child.project_id}
            plan, child_warnings = project_io.plan_save(
                child.document, child.project_settings, target, child.project_dir, child.project_id,
                self._backend_for, fx_presets_dir, project_io.read_session(child.project_dir), child.manifest,
                pending_children=pending, project_fx=project_fx,
            )
            source = target if child.kind == "linked" else self.source_of(child)
            plans.append((child, plan, source))
            warnings.extend(f"{child.title()}: {w}" for w in child_warnings)
        return plans, warnings

    def _record_saved(self, project, path: str, result, source_path: str | None = None) -> None:
        """Records a finished background Save in `project`'s session,
        reconciled with the document as it is now (plan 46 F2): the editor
        stays writable while the zip is written, and an edit or a result
        that landed meanwhile isn't in it, so the project stays dirty. The
        current document is written to the dir first, so a recover finds
        it. Raises `OSError` when the session can't be written."""
        try:
            current = project_io.autosave_to_dir(project.document, project.project_settings, project.project_dir)
        except Exception as e:  # noqa: BLE001 - autosave must never crash the UI
            self.set_status(tr("Autosave failed: {error}", error=e), "error")
            current = None
        if current is not None and current != project.digest:
            project.digest = current
            project.state_cache = None
        project.dirty = current != result.saved_digest
        project_io.record_save(project.project_dir, path, result, source_path=source_path, dirty=project.dirty)

    def _record_child_saves(self, plans, results) -> None:
        for (child, plan, source), result in zip(plans, results):
            child.manifest = dict(plan.manifest)
            try:
                self._record_saved(child, plan.path, result, source_path=source)
            except OSError as e:
                self.set_status(tr("Saved, but couldn't record {title}'s session: {error}", title=child.title(),
                                   error=e), "warning")

    # -- teardown --------------------------------------------------------------------

    def _teardown_children(self, discard: bool) -> None:
        """Releases every open child's lock (deepest first); on Discard its
        dir goes (the parent's bundle, or the linked file, has the last
        saved state), otherwise it's GC'd."""
        for child in sorted(self.children.values(), key=self.depth_of, reverse=True):
            if child.lock is not None:
                if not discard:
                    try:
                        project_io.gc_project_dir(child.project_dir, child.document)
                    except OSError:
                        pass
                child.lock.release()
                child.lock = None
            if discard and child.project_dir:
                project_io.delete_project_dir(child.project_dir)
        self.children.clear()
        self._missing_children.clear()
        self._closed_child_states.clear()
        self.focus = self.level = self.root


def new_split_notes() -> dict:
    """What `take_split_notes` reports: subprojects nobody could speak,
    speaker names no character has, FX names no preset has, and problems in
    a tag's options."""
    return {"titles": [], "unmatched": set(), "missing_fx": set(), "options": []}


def _copy_imported_audio(document, project_dir: str, parent_dir: str | None) -> None:
    """New Subproject's imported audio (phase 5 P3): each recording source
    the moved text's words use, each moved music bed's file and the
    parent's source track (D5, a path relative to `parent_dir`) are copied
    into the child's `audio/imported/` (`project.import_audio_file`) and
    named there, so the child plays and saves them from its own dir. The
    child's `settings["sources"]` keeps only the sources it uses; one whose
    file is missing stays listed with no path. A source track whose file
    is missing is dropped. Recording clips' segments are rebuilt on the
    copies. Only a file under the parent dir's `audio/imported/` is copied
    (`project.audio_file_under`): a legacy `.json` project's paths are
    never checked on load, and one naming any other file must not pull it
    into the child. A bed whose file isn't there loses its path."""
    from kokoro_gui.daw.reference import SOURCE_TRACK_KEY
    from kokoro_gui.daw import imported
    from kokoro_gui.daw.models import SOURCES_KEY

    def parent_file(path):
        return project_io.audio_file_under(parent_dir, path, project_io.AUDIO_IMPORTED)

    used = {w[2] for run in document.runs for w in run.words or () if len(w) > 2}
    sources = {}
    for name in sorted(used):
        entry = dict(document.sources.get(name) or {})
        path = parent_file(document.source_path(name))
        entry["path"] = None
        if path is not None:
            try:
                _source, entry = imported.source_entry(project_io.import_audio_file(path, project_dir))
            except (OSError, project_io.ProjectError):
                pass
        sources[name] = entry
    if sources:
        document.settings[SOURCES_KEY] = sources
    else:
        document.settings.pop(SOURCES_KEY, None)
    for clip in document.clips:
        if not clip.is_bed:
            continue
        path = parent_file(clip.original_audio_path)
        if path is None:
            clip.original_audio_path = None
            continue
        try:
            clip.original_audio_path = project_io.import_audio_file(path, project_dir)
        except (OSError, project_io.ProjectError):
            pass
    if SOURCE_TRACK_KEY in document.settings:
        source_track = project_io.source_track_path(document, parent_dir)
        block = dict(document.settings[SOURCE_TRACK_KEY]) if isinstance(
            document.settings[SOURCE_TRACK_KEY], dict) else {}
        try:
            copied = project_io.import_audio_file(source_track, project_dir) if source_track else None
        except (OSError, project_io.ProjectError):
            copied = None
        relpath = project_io.source_track_relpath(copied, project_dir) if copied else None
        if relpath:
            block["path"] = relpath
            document.settings[SOURCE_TRACK_KEY] = block
        else:
            document.settings.pop(SOURCE_TRACK_KEY, None)
    document.refresh_imported_segments()


def _snap_to_clips(document, start: int, end: int) -> tuple:
    """`[start, end)` widened so no clip is cut: a clip straddling either
    edge comes along whole."""
    for clip in document.clips:
        extent = document.clip_extent(clip.id)
        if extent is None:
            continue
        c_start, c_end = extent
        if c_start < start < c_end:
            start = c_start
        if c_start < end < c_end:
            end = c_end
    return start, end


def _moved_clips(document, start: int, end: int) -> list:
    out = []
    for clip in document.clips:
        extent = document.clip_extent(clip.id)
        if extent is not None and start <= extent[0] and extent[1] <= end:
            out.append(clip)
    return out

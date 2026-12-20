"""Exact public identity resolution, independent of literal value comparison.

Callers supply fixed public records (or their already disclosed projection).
This owner does not retrieve, invent aliases, authorize actions or use a gold
value to break ties. Fuzzy spelling is deliberately not identity evidence.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence
import re


def identity_token(value: str) -> str:
    return " ".join(str(value or "").split()).casefold()


@dataclass(frozen=True)
class PublicIdentity:
    public_id: str
    label: str = ""
    aliases: tuple[str, ...] = ()
    source_digest: str = ""
    label_is_reference: bool = True

    @property
    def reference_tokens(self) -> frozenset[str]:
        names = (self.public_id, *self.aliases, *((self.label,) if self.label_is_reference else ()))
        return frozenset(identity_token(name) for name in names if identity_token(name))

    def to_dict(self) -> dict:
        return {"public_id": self.public_id, "label": self.label,
                "aliases": list(self.aliases), "source_digest": self.source_digest}


@dataclass(frozen=True)
class IdentityResolution:
    mention: str
    candidates: tuple[PublicIdentity, ...]
    basis: str = ""

    @property
    def status(self) -> str:
        return "unique" if len(self.candidates) == 1 else "ambiguous" if self.candidates else "not_found"

    @property
    def public_id(self) -> str:
        return self.candidates[0].public_id if self.status == "unique" else ""

    def to_dict(self) -> dict:
        return {"mention": self.mention, "status": self.status, "basis": self.basis,
                "candidates": [candidate.to_dict() for candidate in self.candidates]}


def resolve_public_identity(mention: str, entries: Iterable[PublicIdentity]) -> IdentityResolution:
    mention = str(mention or "").strip()
    entries = tuple(entries)
    by_id = {entry.public_id: entry for entry in entries}
    if len(by_id) != len(entries):
        raise ValueError("public_identity_duplicate_id")
    if mention in by_id:
        return IdentityResolution(mention, (by_id[mention],), "canonical_id")
    token = identity_token(mention)
    matches = tuple(sorted((entry for entry in entries if token and token in entry.reference_tokens),
                           key=lambda entry: entry.public_id))
    return IdentityResolution(mention, matches, "public_name_or_alias" if matches else "")


def question_identity_mentions(question: str) -> frozenset[str]:
    """Exact contiguous mention candidates; no gold names or synonym expansion.

    Backend lookup may recall native case variants; identity equivalence
    remains whitespace/case only. Budgets belong to the bounded lookup, not
    to value comparison or the denotation of an existing action.
    """
    if not str(question or "").strip():
        return frozenset()
    from tot.question_understanding import question_reading
    reading = question_reading(str(question or ""))
    if reading is not None:
        return frozenset(item["text"] for item in reading["reading"]["mentions"])
    tokens = str(question or "").split()
    return frozenset(
        " ".join(tokens[start:stop]).strip(' .,;:!?\"')
        for start in range(len(tokens)) for stop in range(start + 1, len(tokens) + 1)
        if len(re.sub(r"\W", "", " ".join(tokens[start:stop]))) >= 3
    )


def question_identity_names(question: str) -> frozenset[str]:
    return frozenset(identity_token(value) for value in question_identity_mentions(question))


def identity_name_variants(name: str) -> tuple[str, ...]:
    """Indexable spelling/case variants; ordinary literal equality is unchanged."""
    name = str(name or "").strip()
    lower = name.lower()
    return tuple(sorted({name, lower, name.title(), name.upper(),
                         name[:1].upper() + name[1:], lower[:1].upper() + lower[1:]} - {""}))


def identity_query_batches(terms: Iterable[str], *, max_bytes: int) -> tuple[tuple[str, ...], ...]:
    """Batch already-escaped index terms by their actual UTF-8 VALUES size."""
    if type(max_bytes) is not int or max_bytes <= 0:
        raise ValueError("identity_query_budget_invalid")
    batches = []
    current = []
    size = 0
    for term in sorted(set(terms)):
        cost = len(term.encode("utf-8"))
        if cost > max_bytes:
            raise ValueError("identity_lookup_term_budget")
        if current and size + 1 + cost > max_bytes:
            batches.append(tuple(current))
            current, size = [], 0
        size += cost + bool(current)
        current.append(term)
    if current:
        batches.append(tuple(current))
    return tuple(batches)


def select_identity_candidate_page(groups: Mapping[str, Sequence[str]], *, limit: int) -> tuple[str, ...]:
    """Give independent mentions a turn; this page never asserts uniqueness.

    A high-ambiguity or long mention cannot exhaust every shorter mention's
    opportunity. Backends retain each mention's own continuation receipt.
    """
    if type(limit) is not int or limit <= 0:
        raise ValueError("identity_candidate_limit_invalid")
    queues = [iter(dict.fromkeys(groups[mention])) for mention in sorted(groups, key=lambda name: (-len(name), name))]
    selected = []
    seen = set()
    while queues and len(selected) < limit:
        remaining = []
        for queue in queues:
            identifier = next((value for value in queue if value not in seen), None)
            if identifier is not None:
                selected.append(identifier)
                seen.add(identifier)
                remaining.append(queue)
                if len(selected) == limit:
                    break
        queues = remaining
    return tuple(sorted(selected))


class IdentityProposalIndex:
    """Bounded lexical proposals over an explicitly identified native resource.

    This index never creates aliases or resolves an identity. Consumers disclose
    the native record, matching phrase and proposal basis before choosing an ID.
    """

    def __init__(self, names: Iterable[str]):
        from collections import defaultdict
        self.names = tuple(sorted(set(name for name in names if name)))
        self.normalized = {}
        self.trigrams, self.words, self.acronyms = defaultdict(set), defaultdict(set), defaultdict(set)
        for name in self.names:
            token = self._normalize(name)
            self.normalized[name] = token
            for gram in self._grams(token):
                self.trigrams[gram].add(name)
            words = token.split()
            for word in words:
                self.words[word].add(name)
            if len(words) > 1:
                self.acronyms[''.join(word[0] for word in words)].add(name)

    @staticmethod
    def _normalize(text):
        import unicodedata
        return ' '.join(re.findall(r'\w+', unicodedata.normalize('NFKC', text).casefold()))

    @staticmethod
    def _grams(token):
        return {token[index:index + 3] for index in range(max(0, len(token) - 2))}

    def propose(self, question: str, *, per_mention: int = 8) -> list[dict]:
        from collections import Counter
        from difflib import SequenceMatcher
        proposals = []
        for mention in sorted(question_identity_mentions(question), key=lambda value: (-len(value), value)):
            token = self._normalize(mention)
            if len(token) < 4 and not (mention.isupper() and len(token) >= 3):
                continue
            grams = self._grams(token)
            counts = Counter(name for gram in grams for name in self.trigrams.get(gram, ()))
            pool = {name for name, count in counts.items() if count >= max(1, len(grams) * .45)}
            acronym_matches = self.acronyms.get(token, ()) if mention.isupper() else ()
            pool.update(acronym_matches)
            words = token.split()
            if len(token) >= 5:
                pool.update(set.intersection(*(set(self.words.get(word, ())) for word in words)))
            matches = []
            for name in pool:
                native = self.normalized[name]
                if identity_token(mention) == identity_token(name):
                    continue  # Exact native lookup owns equivalence.
                ratio = SequenceMatcher(None, token, native, autojunk=False).ratio()
                basis = ''
                if token == native:
                    basis, score = 'normalized_spelling', 1.0
                elif name in acronym_matches:
                    basis, score = 'acronym', 1.0
                elif ratio >= .84:
                    basis, score = 'spelling', ratio
                elif len(token) >= 5 and set(words) <= set(native.split()) and len(native.split()) <= len(words) + 2:
                    basis, score = 'name_fragment', ratio
                elif (len(words) == 1 and len(native.split()) == 1 and min(len(token), len(native)) >= 7):
                    prefix = 0
                    for left, right in zip(token, native):
                        if left != right:
                            break
                        prefix += 1
                    if prefix >= max(6, .65 * min(len(token), len(native))):
                        basis, score = 'word_stem', ratio
                elif (len(words) > 1 and len(words) == len(native.split())
                      and all(len(left) >= 3 and right.startswith(left) for left, right in zip(words, native.split()))):
                    basis, score = 'word_prefix', ratio
                if basis:
                    matches.append((score, name, basis))
            matches.sort(key=lambda row: (-row[0], row[1], row[2]))
            for score, name, basis in matches[:per_mention]:
                proposals.append({'mention': mention, 'native_name': name, 'basis': basis, 'score': round(score, 4)})
        return proposals


def public_identity_semantics(record: Mapping) -> dict:
    """Native metadata/coverage affect authority; opaque provenance does not."""
    return {key: value for key, value in record.items() if key != 'source_digest'}


def render_identity_candidates(records: Sequence[Mapping]) -> str:
    """Compact public native metadata; opaque row hashes remain in receipts."""
    import hashlib
    import json
    if not records:
        return ''
    rows = [public_identity_semantics(record) for record in records]
    shared = {key: value for key, value in rows[0].items()
              if key not in {'public_id', 'label', 'aliases', 'matched_names', 'proposals'}
              and all(row.get(key) == value for row in rows[1:])}
    payload = {'defaults': shared,
               'candidates': [{key: value for key, value in row.items() if key not in shared and value not in ([], '')} for row in rows]}
    digest = hashlib.sha256(json.dumps(list(records), sort_keys=True).encode()).hexdigest()
    return ('Public identity candidates (selection requires the question, native types and public graph paths; '
            'proposals are not aliases):\nsource_digest=' + digest + '\n'
            + json.dumps(payload, ensure_ascii=False, separators=(',', ':')) + '\n\n')


def identity_candidate_catalog(records: Sequence[Mapping], *, presentation_style: str = "legacy", category_reference_mode: str = "id"):
    """Project native candidate facts into the existing taxonomy/page owner."""
    import json
    from .catalog import SchemaEntry, SchemaNavigator, SchemaScope, SchemaInventory, SchemaBinding
    from tot.ontology.schema_taxonomy import build_schema_taxonomy, SchemaPathPart

    entries, paths = [], {}
    for record in records:
        identifier = record['public_id']
        details = {key: record[key] for key in ('types', 'node_kind', 'canonical_name_count', 'proposals') if record.get(key)}
        entry = SchemaEntry(identifier, ('identity_select',), label=record['label'],
                            aliases=tuple(record.get('aliases') or ()), scope_kinds=('catalog',),
                            value_types=('entity_reference',), source_id='kb_native_identity_candidates',
                            source_digest=record['source_digest'],
                            description=json.dumps(details, ensure_ascii=False, separators=(',', ':')))
        entries.append(entry)
        mentions = list(record.get('matched_names') or ()) + [item['mention'] for item in record.get('proposals') or ()]
        mention = min(mentions, key=lambda value: (-len(value), value)) if mentions else record['label']
        paths[identifier] = (SchemaPathPart("mention:" + identity_token(mention), identity_token(mention)),)
    taxonomy = build_schema_taxonomy(entries, paths=paths, provider_id='kb_native_identity_candidates',
                                     namespace='identity_candidates')
    scope = SchemaScope('catalog', 'identity_candidates')
    inventory = SchemaInventory(scope, tuple(entries), tuple(SchemaBinding(entry.public_id, entry.capabilities,
                                 value_types=entry.value_types) for entry in entries), complete=True,
                                 mode='question_native_candidates', source_digest=taxonomy.digest)
    return SchemaNavigator(taxonomy, presentation_style=presentation_style, category_reference_mode=category_reference_mode), inventory


def collect_identity_candidates(backend, question: str, receipt: Mapping, *, read_page_size: int = 128) -> tuple[dict, ...]:
    """Read complete native match domains independently of display capacity.

    Every backend read stays bounded and cursor-checked. The immutable native
    records feed SchemaNavigator; they grant no authority until displayed.
    A failed page cannot publish a supposedly complete candidate catalog.
    """
    import copy
    import json
    records = {row['public_id']: copy.deepcopy(row) for row in receipt.get('candidates', ())}
    groups = [(tuple(group['native_names']), ()) for group in receipt.get('groups', ())]
    from tot.question_understanding import question_reading
    reading = question_reading(question)
    if reading is not None:
        for mention in reading['reading']['mentions']:
            for term in mention['search_terms']:
                if identity_token(term) != identity_token(mention['text']):
                    groups.append((identity_name_variants(term), ({
                        'mention': mention['text'], 'native_name': term,
                        'basis': 'llm_question_proposal', 'reading_digest': reading['cache_key'],
                    },)))
    proposal_lookup = getattr(backend, 'public_identity_proposals', None)
    if callable(proposal_lookup):
        proposed = {}
        for proposal in proposal_lookup(question):
            proposed.setdefault(proposal['native_name'], []).append(proposal)
        groups.extend(((name,), tuple(proposals)) for name, proposals in sorted(proposed.items()))
    cache = getattr(backend, '_identity_native_page_cache', None)
    if cache is None:
        cache = backend._identity_native_page_cache = {}
    for native_names, proposals in groups:
        after = ''
        while True:
            key = (tuple(sorted(native_names)), read_page_size, after)
            page = cache.get(key)
            if page is None:
                page = backend.public_identity_candidate_page(native_names, limit=read_page_size, after_id=after)
                if page.get('complete') is not True:
                    raise ValueError('identity_catalog_page_incomplete')
                cache[key] = copy.deepcopy(page)
            for raw in page['candidates']:
                row = copy.deepcopy(raw)
                previous = records.get(row['public_id']) or {}
                row['matched_names'] = sorted(set(previous.get('matched_names') or ()) | (
                    set(row.get('matched_names') or ()) if not proposals else set()))
                combined = list(previous.get('proposals') or ()) + list(proposals)
                if combined:
                    row['proposals'] = [json.loads(value) for value in sorted({json.dumps(value, sort_keys=True) for value in combined})]
                records[row['public_id']] = row
            if not page.get('has_more'):
                break
            cursor = page.get('next_after') or ''
            if not cursor or cursor <= after:
                raise ValueError('identity_catalog_cursor_not_advancing')
            after = cursor
    # An alias can name one entity while its canonical label names several.
    # Close that native name group so the same public catalog can disclose all
    # members; a partial display still cannot authorize the complete lookup.
    close_names = getattr(backend, 'complete_public_identity_names', None)
    if callable(close_names):
        missing = {row['label'] for row in records.values() if row.get('canonical_name_count', 0) >
                   sum(other['label'].casefold() == row['label'].casefold() for other in records.values())}
        for name in sorted(missing):
            after = ''
            while True:
                page = backend.public_identity_candidate_page([name], limit=read_page_size, after_id=after)
                if page.get('complete') is not True:
                    raise ValueError('identity_catalog_name_group_incomplete')
                for raw in page['candidates']:
                    records.setdefault(raw['public_id'], {**raw, 'matched_names': [], 'proposals': [
                        {'mention': name, 'native_name': name, 'basis': 'canonical_name_group'}]})
                if not page.get('has_more'):
                    break
                cursor = page.get('next_after') or ''
                if not cursor or cursor <= after:
                    raise ValueError('identity_catalog_cursor_not_advancing')
                after = cursor
    return tuple(records[key] for key in sorted(records))


def disclosed_identity_candidates(records: Sequence[Mapping]) -> list[dict]:
    """Derive name completeness from the count and IDs in this public display."""
    import copy
    # Inputs may be immutable replay receipts. Own the rows whose derived
    # completeness flag we update; never mutate their historical evidence.
    result = copy.deepcopy([dict(row) for row in records])
    by_name = {}
    for row in result:
        by_name.setdefault(identity_token(row['label']), set()).add(row['public_id'])
    for row in result:
        count = row.get('canonical_name_count')
        if count is not None:
            if type(count) is not int or count <= 0:
                raise ValueError('identity_canonical_name_count_invalid')
            row['name_lookup_complete'] = len(by_name[identity_token(row['label'])]) == count
    return result


NAMED_REFERENCE_TYPES = frozenset({'entity_name', 'class_name', 'class_name_set'})
NAMED_REFERENCE_CONTRACT = 'named_resource_reference_v1'
SCOPED_NAME_FILTER_CONTRACT = 'scoped_name_filter_v2'
PUBLIC_CLASS_CHOICE_CONTRACT = 'public_class_choice_v1'
RESOURCE_REFERENCE_MODES = frozenset({'id', 'named_v1', 'named_v2'})


def named_references_enabled(mode: str) -> bool:
    return mode in {'named_v1', 'named_v2'}


def scoped_name_filter(action: Mapping, mode: str) -> bool:
    return (mode == 'named_v2' and action.get('name') == 'Filter'
            and (action.get('args') or {}).get('value_type') == 'entity_name')


def normalize_resource_name(value: str) -> str:
    """v2 exact names: lowercase and collapse ASCII whitespace; no fuzzy aliases.

    SPARQL LCASE has lowercase, not Python casefold semantics (e.g. ß != ss).
    Keep this distinct from the older identity candidate retrieval vocabulary.
    """
    return re.sub(r'[ \t\r\n]+', ' ', str(value)).strip(' ').lower()


def unique_public_selection(queries: Mapping, name: str, kind: str, identifier: str) -> bool:
    """Candidate membership alone is not a teacher's disambiguation proof."""
    return any(query.get('name') == name and query.get('kind') == kind
               and query.get('contract') == NAMED_REFERENCE_CONTRACT
               and query.get('complete') is True and query.get('status') == 'unique'
               and query.get('resolved_ids') == [identifier]
               and [row.get('public_id') for row in query.get('candidates') or ()] == [identifier]
               for query in queries.values())


def public_class_choice_facts(row: Mapping) -> dict:
    """The SAME semantic projection is rendered and checked by the teacher.

    IDs, digests, list order, counts and page positions are not disambiguation
    facts. A qualified ontology path is meaningful schema, not an opaque MID.
    """
    schema = row.get('class_schema') or {}
    if (schema.get('contract') != PUBLIC_CLASS_CHOICE_CONTRACT
            or schema.get('public_id') != row.get('public_id') or not schema.get('source_digest')):
        return {}
    facts = {}
    for key in ('ontology_context', 'description'):
        if str(schema.get(key) or '').strip():
            facts[key] = str(schema[key]).strip()
    parents = sorted({str(parent.get('label') or '').strip() for parent in schema.get('parents') or ()} - {''})
    if parents:
        facts['parents'] = parents
    relations = sorted({str(prop.get('label') or '').strip() + ' ('
                        + ', '.join(prop.get('domain_labels') or ()) + ' -> '
                        + ', '.join(prop.get('range_labels') or ()) + ')'
                        for prop in schema.get('relation_constraints') or () if prop.get('label')})
    if relations:
        facts['declared_relations_sample'] = relations
    # A generic topic/range-navigation label alone is not an identity proof.
    if facts and schema.get('catalog_path'):
        facts['catalog_path'] = list(schema['catalog_path'])
    return facts


def public_class_selection_proof(queries: Mapping, identifier: str, *, name: str = '') -> dict:
    """Admit learnable public schema choices, not just unique-name lookups.

    This does not predict the correct answer or choose a preferred namespace.
    It verifies that a teacher label has visible, distinguishing semantics.
    Only currently public pages count; metadata is never fetched for a target.
    """
    import json
    eligible = {key: query for key, query in queries.items()
                if query.get('kind') == 'classes' and (not name or query.get('name') == name)
                and query.get('contract') == NAMED_REFERENCE_CONTRACT}
    for query in eligible.values():
        if unique_public_selection({'query': query}, query['name'], 'classes', identifier):
            return {'basis': 'unique_public_name', 'public_id': identifier, 'name': query['name']}
    rows = {row['public_id']: row for query in eligible.values() if query.get('page_complete') is True
            for row in query.get('candidates') or ()}
    target = rows.get(identifier)
    if not target or not identity_token(target.get('label', '')):
        return {}
    facts = public_class_choice_facts(target)
    if not facts:
        return {}
    def signature(row):
        # Normalize spelling, but never count the resource ID as a difference.
        return identity_token(json.dumps(public_class_choice_facts(row), sort_keys=True, ensure_ascii=False))
    duplicates = [row for key, row in rows.items() if key != identifier
                  and identity_token(row.get('label', '')) == identity_token(target['label'])
                  and signature(row) == signature(target)]
    if duplicates:
        return {}
    return {'basis': 'public_schema_choice', 'public_id': identifier,
            'label': target['label'], 'facts': facts}


def named_resource_request(action: Mapping) -> dict | None:
    """Read the explicit public name-reference syntax; never guess from spelling."""
    args = action.get('args') or {}
    name = action.get('name')
    if name == 'Expand' and 'name' in args:
        return {'name': str(args['name']).strip(), 'kind': str(args.get('catalog_scope', '')),
                'after': str(args.get('after', '')), 'cardinality': 'one', 'path': ''}
    value_type = args.get('value_type')
    if not isinstance(value_type, str) or value_type not in NAMED_REFERENCE_TYPES or name not in {'Filter', 'ClassSet', 'MatchFact'}:
        return None
    key = 'type' if name == 'ClassSet' else 'value'
    value = args.get(key)
    if not isinstance(value, str) or not value.strip():
        return None
    return {'name': value.strip(), 'kind': 'identities' if value_type == 'entity_name' else 'classes',
            'after': '', 'cardinality': 'name_set' if value_type == 'class_name_set' else 'one',
            'path': 'args.' + key,
            'field': str(args.get('attr', '')) if name == 'Filter' and value_type == 'entity_name' else ''}


def query_named_resources(backend, request: Mapping, *, class_metadata=None) -> dict:
    """One provider lookup and one identity decision for all execution consumers.

    Lookup is independent of current result membership and of any teacher ID.
    Page completeness is distinct from all-name lookup completeness.
    """
    name, kind = str(request['name']), str(request['kind'])
    if kind not in {'identities', 'classes'}:
        raise ValueError('named_reference_catalog_invalid')
    provider = getattr(backend, 'public_named_reference_page', None)
    if not callable(provider):
        raise ValueError('named_reference_provider_unavailable')
    def read(field=""):
        after = str(request.get('after', ''))
        page = provider(name, kind=kind, field=field, cardinality=str(request.get('cardinality', 'one')), after_id=after, limit=32)
        candidates = list(page.get('candidates') or ())
        # Source name-sets include every page; display limits never truncate them.
        while request.get('cardinality') == 'name_set' and page.get('complete') is True and page.get('has_more'):
            cursor = str(page.get('next_after') or '')
            if not cursor or cursor <= after:
                raise ValueError('named_reference_cursor_not_advancing')
            after = cursor
            page = provider(name, kind=kind, field=field, cardinality=str(request.get('cardinality', 'one')), after_id=after, limit=32)
            candidates.extend(page.get('candidates') or ())
        if page.get('complete') is not True:
            return {'contract': NAMED_REFERENCE_CONTRACT, 'name': name, 'kind': kind,
                    'status': 'incomplete', 'candidates': [], 'complete': False}
        identities = [PublicIdentity(str(row['public_id']), str(row.get('label', '')),
                        tuple(row.get('aliases') or ()), str(row.get('source_digest', ''))) for row in candidates]
        resolution = resolve_public_identity(name, identities)
        if {r.public_id for r in resolution.candidates} != {r.public_id for r in identities}:
            raise ValueError('named_reference_candidate_name_mismatch')
        complete = not bool(page.get('has_more')) and not bool(request.get('after'))
        status = 'incomplete' if not complete else resolution.status
        if complete and candidates and request.get('cardinality') == 'name_set':
            status = 'name_set'
        return {'contract': NAMED_REFERENCE_CONTRACT, 'name': name, 'kind': kind,
                'status': status, 'complete': complete, 'page_complete': True,
                'field': str(request.get('field', '')), 'basis': 'global_property_object' if field else 'native_name',
                'candidates': candidates, 'after': str(request.get('after', '')),
                'next_after': str(page.get('next_after') or ''),
                'resolved_ids': [r.public_id for r in resolution.candidates] if status in {'unique', 'name_set'} else []}

    receipt = read()
    field = str(request.get('field', '') or (getattr(backend, 'named_reference_class_field', '') if kind == 'classes' else ''))
    if (field and receipt.get('page_complete') and receipt['status'] in {'ambiguous', 'incomplete'}
            and not request.get('after')):
        scoped = read(field)
        if scoped.get('status') == 'unique':
            receipt = scoped
        # An incomplete role lookup cannot establish uniqueness. A role with
        # no objects does not erase known identities or manufacture Filter([]).
    if kind == 'classes' and request.get('cardinality') != 'name_set' and class_metadata is not None:
        metadata = class_metadata([row['public_id'] for row in receipt.get('candidates') or ()])
        receipt['candidates'] = [{**row, **({'class_schema': metadata[row['public_id']]}
                                           if row['public_id'] in metadata else {})}
                                 for row in receipt.get('candidates') or ()]
    return receipt


def named_reference_query_allowed(action: Mapping, frontier) -> bool:
    """A public lookup capability, not a claim that its result was already visible."""
    request = named_resource_request(action)
    if request is None or request['kind'] not in {'identities', 'classes'}:
        return False
    if NAMED_REFERENCE_CONTRACT not in frontier.protocol_constants:
        return False
    if not request.get('after'):
        return True
    for record in frontier.identity_queries.values():
        if (record.get('name') == request['name'] and record.get('kind') == request['kind']
                and record.get('next_after') == request['after']):
            return True
    return False


def lower_named_resource_action(action: Mapping, receipt: Mapping) -> dict:
    """Lower only a completed runtime resolution, with no teacher input."""
    import copy
    request = named_resource_request(action)
    if (request is None or action.get('name') == 'Expand'
            or receipt.get('contract') != NAMED_REFERENCE_CONTRACT
            or receipt.get('name') != request['name'] or receipt.get('kind') != request['kind']
            or receipt.get('field', '') != request.get('field', '')
            or receipt.get('complete') is not True):
        raise ValueError('named_reference_resolution_incomplete')
    ids = list(receipt.get('resolved_ids') or ())
    expected = 'name_set' if request['cardinality'] == 'name_set' else 'unique'
    if receipt.get('status') != expected or not ids or (expected == 'unique' and len(ids) != 1):
        raise ValueError('named_reference_' + str(receipt.get('status') or 'invalid'))
    lowered = copy.deepcopy(dict(action))
    key = request['path'].split('.')[-1]
    lowered['args'][key] = ids if expected == 'name_set' else ids[0]
    if lowered['name'] == 'ClassSet':
        lowered['args'].pop('value_type', None)
    else:
        lowered['args']['value_type'] = 'entity_reference'
    return lowered


def render_named_reference_query(receipt: Mapping) -> str:
    """Only ambiguity/navigation exposes candidates; success needs no MID menu."""
    import json
    lines = ['Name query: ' + json.dumps(receipt.get('name', ''), ensure_ascii=False)
             + ' | ' + str(receipt.get('kind', '')) + ' | ' + str(receipt.get('status', 'incomplete'))]
    for row in receipt.get('candidates') or ():
        lines.append('  ' + str(row['public_id']) + ' | ' + str(row.get('label', ''))
                     + ' | types=' + json.dumps(row.get('types') or (), ensure_ascii=False))
        for key, value in public_class_choice_facts(row).items():
            lines.append('    ' + key + ': ' + (value if isinstance(value, str) else '; '.join(value)))
    if any(public_class_choice_facts(row) for row in receipt.get('candidates') or ()):
        lines.append('Type descriptions support choosing a public ClassSet ID from the question and graph knowledge; '
                     'names need not be globally unique. Schema notes do not disclose fields on an entity set.')
    if receipt.get('next_after'):
        lines.append('Continue: ' + json.dumps({'name': 'Expand', 'args': {
            'catalog_scope': receipt['kind'], 'name': receipt['name'], 'after': receipt['next_after']}}, ensure_ascii=False))
    elif receipt.get('status') == 'ambiguous':
        lines.append('Choose a disclosed identity only after disambiguation; this query created no data set.')
    return '\n'.join(lines)

"""Class labels are learnable schema choices, not globally unique name lookups."""
from copy import deepcopy
from dataclasses import replace

from tests.test_named_resource_references import frontier
from tot.protocol.identity import (
    NAMED_REFERENCE_CONTRACT, PUBLIC_CLASS_CHOICE_CONTRACT, SCOPED_NAME_FILTER_CONTRACT,
    public_class_choice_facts, public_class_selection_proof, render_named_reference_query, query_named_resources,
)
from tot.protocol.evidence import EvidenceFrontierBuilder, attest_evidence_frontier, load_evidence_attestation
from tot.protocol.authorization import authorize
from tot.protocol.grounding import grounding_planner
from tot.planner.plan_actions import PlanActionAdapter, PlanExecutionView
from tot.agent.catalog_provider import public_class_choice_metadata
from tests.test_schema_provider_inputs import FreebaseSchemaFixture


def candidate(identifier, *, path='', description='', parents=()):
    return {'public_id': identifier, 'label': 'Author', 'types': ['type.type'],
            'class_schema': {'contract': PUBLIC_CLASS_CHOICE_CONTRACT, 'public_id': identifier,
                'source_digest': 'frozen-native-schema', 'ontology_context': path,
                'description': description, 'parents': [{'id': str(i), 'label': label} for i, label in enumerate(parents)]}}


def receipt(*rows, complete=True, after='', next_after=''):
    return {'contract': NAMED_REFERENCE_CONTRACT, 'name': 'Author', 'kind': 'classes',
            'complete': complete, 'page_complete': True, 'status': 'ambiguous' if complete else 'incomplete',
            'candidates': list(rows), 'resolved_ids': [], 'after': after, 'next_after': next_after}


def current(query):
    return EvidenceFrontierBuilder.from_observation_records(entries=[{'step': 1, 'shown_catalogs': {
        'named': {'identity_query': query}}}], protocol_constants={
            **frontier().protocol_constants, SCOPED_NAME_FILTER_CONTRACT: {'kind': 'protocol'}})


def test_two_meaningful_public_types_are_both_selectable_without_namespace_preference():
    q = receipt(candidate('book.author', path='book / author'),
                candidate('base.special.author', path='special / author', description='Authors in a specialist collection'))
    for row in q['candidates']:
        proof = public_class_selection_proof({'q': q}, row['public_id'], name='Author')
        assert proof['basis'] == 'public_schema_choice'
        assert proof['facts']['ontology_context'] in render_named_reference_query(q)
        view = PlanExecutionView(resource_reference_mode='named_v2', label_for=lambda _: 'Author', identity_queries={'q': q})
        step = {'kind': 'classset', 'classset': {'type': row['public_id']}}
        materialized = PlanActionAdapter().materialize(step, view)
        assert materialized.wire_action == {'name': 'ClassSet', 'args': {'type': row['public_id']}}
        f = current(q)
        for public in (f, load_evidence_attestation(attest_evidence_frontier(f))):
            result = grounding_planner.plan(materialized.wire_action, public)
            assert result.ready
            assert result.to_dict()['class_selection_evidence'] == proof


def test_native_descriptions_and_parent_types_can_distinguish_opaque_ids():
    q = receipt(candidate('Q1', parents=['Person']), candidate('Q2', parents=['Organization']))
    assert public_class_selection_proof({'q': q}, 'Q1')
    assert public_class_selection_proof({'q': q}, 'Q2')
    for r in q['candidates']:
        r['class_schema']['parents'] = []
        r['class_schema']['description'] = 'A writer of books' if r['public_id']=='Q1' else 'An organization publishing books'
    assert public_class_selection_proof({'q': q}, 'Q1')


def test_opaque_id_and_digest_differences_do_not_disambiguate_identical_semantics():
    q = receipt(candidate('m.opaque1', parents=['Person']), candidate('m.opaque2', parents=['Person']))
    q['candidates'][1]['class_schema']['source_digest'] = 'different-hash'
    q['candidates'][1]['instance_count'] = 9999
    assert not public_class_selection_proof({'q': q}, 'm.opaque1')
    assert not public_class_selection_proof({'q': q}, 'm.opaque2')
    # Raw teacher actions cannot bypass the shared proof owner.
    a = {'name': 'ClassSet', 'args': {'type': 'm.opaque1'}}
    assert authorize(a, current(q)).allowed
    assert grounding_planner.plan(a, current(q)).reason == 'named_reference_disambiguation_unproven'


def test_no_description_no_semantics_missing_target_or_mismatched_metadata_fail_closed():
    q = receipt(candidate('m.a'), candidate('m.b'))
    assert not public_class_selection_proof({'q': q}, 'm.a')
    assert not public_class_selection_proof({'q': q}, 'm.not-visible')
    q['candidates'][0]['class_schema'].update(ontology_context='book / author', public_id='m.b')
    assert not public_class_choice_facts(q['candidates'][0])


def test_pagination_and_strict_window_use_only_current_public_choices():
    first = receipt(candidate('book.author', path='book / author'), complete=False, next_after='book.author')
    next_page = receipt(candidate('base.film.author', path='film / author'), complete=False, after='book.author')
    assert public_class_selection_proof({'first': first}, 'book.author')
    assert not public_class_selection_proof({'next': next_page}, 'book.author')
    hidden = EvidenceFrontierBuilder.from_observation_records(entries=[{'compressed': True, 'shown_catalogs': {
        'named': {'identity_query': first}}}], protocol_constants=current(first).protocol_constants)
    assert not public_class_selection_proof(hidden.identity_queries, 'book.author')
    assert not authorize({'name': 'ClassSet', 'args': {'type': 'book.author'}}, hidden).allowed


def test_metadata_collection_receives_all_candidates_but_no_question_or_teacher_id():
    class Backend:
        def public_named_reference_page(self, name, **kwargs):
            return {'complete': True, 'has_more': False, 'candidates': [candidate('C1'), candidate('C2')]}
    calls = []
    def metadata(ids):
        calls.append(ids)
        return {key: candidate(key, path=path)['class_schema'] for key, path in [('C1','book / author'),('C2','film / author')]}
    request = {'name': 'Author', 'kind': 'classes', 'cardinality': 'one', 'after': '', 'path': 'args.type'}
    q = query_named_resources(Backend(), request, class_metadata=metadata)
    assert calls == [['C1','C2']]
    assert q['status'] == 'ambiguous' and not q['resolved_ids']
    assert public_class_selection_proof({'q': q}, 'C1')
    # Descriptive relation notes confer no schema authority on any entity set.
    q['candidates'][0]['class_schema']['relation_constraints'] = [
        {'id':'secret.field','label':'secret field','domain_labels':['Author'],'range_labels':['Book']}]
    f = current(q)
    assert not authorize({'name':'Filter','args':{'from_set':'S0','attr':'secret.field','op':'==','value':'x'}},f).allowed


def test_frozen_catalog_projection_uses_existing_ontology_for_every_requested_type():
    g = FreebaseSchemaFixture()
    metadata = public_class_choice_metadata(g, ['film.film','film.director','unreferenced.child'])
    assert set(metadata) == {'film.film','film.director','unreferenced.child'}
    assert 'film' in metadata['film.film']['ontology_context']
    assert metadata['unreferenced.child']['parents'][0]['label'] == 'parent'
    assert metadata['film.film']['contract'] == PUBLIC_CLASS_CHOICE_CONTRACT
    assert 'values' not in repr(metadata) and 'instance_count' not in repr(metadata)


def test_user_storage_handles_and_opaque_navigation_positions_are_not_semantic_differences():
    g = FreebaseSchemaFixture()
    g.type_parents = {'user.alice.default_domain.author': [], 'user.bob.default_domain.author': []}
    metadata = public_class_choice_metadata(g, list(g.type_parents))
    rows = [{'public_id': identifier, 'label': 'Author', 'class_schema': schema} for identifier, schema in metadata.items()]
    q = receipt(*rows)
    assert rows[0]['class_schema']['ontology_context'] == rows[1]['class_schema']['ontology_context']
    assert not public_class_selection_proof({'q':q}, rows[0]['public_id'])


def test_existing_public_class_catalog_does_not_require_redundant_name_query():
    from tests.test_schema_evidence_v2 import evidence, surface
    f = evidence(surface('catalog', 'classes', field='film.film',
                         capabilities=('class_select',), value_types=()))
    f = replace(f, protocol_constants=current(receipt()).protocol_constants)
    assert grounding_planner.plan({'name':'ClassSet', 'args':{'type':'film.film'}}, f).ready

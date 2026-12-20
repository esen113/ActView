"""Names proposed from graph knowledge do not need a pre-disclosed MID/value."""
from copy import deepcopy
from dataclasses import replace

import pytest
from tests.test_schema_evidence_v2 import evidence, surface, observation
from tot.protocol.actions import action_registry, ActionSchemaError
from tot.protocol.authorization import authorize
from tot.protocol.evidence import EvidenceFrontier, EvidenceFrontierBuilder, attest_evidence_frontier, load_evidence_attestation
from tot.protocol.grounding import grounding_planner
from tot.protocol.identity import (NAMED_REFERENCE_CONTRACT, named_resource_request,
    query_named_resources, lower_named_resource_action)
from tot.planner.plan_actions import PlanExecutionView, PlanActionAdapter
from tot.protocol.intents import IdentityReference
from tot.agent.kqapro_graph_funcs import KQAProGraphFuncs


def frontier(*, datatype='entity_reference', field='relation', visible=True, kind='entity_set'):
    result = evidence(surface(kind, field=field, value_types=(datatype,), entries=visible), question='Which items?')
    return replace(result, protocol_constants={NAMED_REFERENCE_CONTRACT: {'kind': 'protocol'}})


def action(name='College/University', marker='entity_name'):
    return {'name': 'Filter', 'args': {'from_set': 'S0', 'attr': 'relation', 'op': '==', 'value': name, 'value_type': marker}}


@pytest.mark.parametrize('name', ['College/University', 'John Singleton', 'Andy', 'a previously unmentioned concept'])
def test_graph_prior_name_needs_no_question_or_observation_value(name):
    f = frontier()
    result = authorize(action(name), f)
    assert result.allowed, result
    assert not f.entities and not f.values
    row = next(r for r in result.requirements if r['id'] == 'args.value')
    assert row['source']['kind'] == 'protocol'
    assert result.canonical_action == action(name)
    assert authorize(action(name), load_evidence_attestation(attest_evidence_frontier(f))).allowed


def test_names_do_not_bypass_hidden_wrong_scope_or_literal_fields():
    assert not authorize(action(), frontier(visible=False)).allowed
    a = action(); a['args']['from_set'] = 'S1'
    assert not authorize(a, frontier()).allowed
    assert not authorize(action(), frontier(datatype='string')).allowed
    a = action(); a['args']['value_type'] = 'entity_reference'
    assert not authorize(a, frontier()).allowed
    a = action(); a['args']['value_type'] = 'string'
    assert not authorize(a, frontier(datatype='string')).allowed
    assert not authorize(action(), replace(frontier(), protocol_constants={})).allowed


def backend(count=1, concept_count=1):
    return KQAProGraphFuncs(kb_data={
        'concepts': {f'C{i:03}': {'name': 'College/University', 'instanceOf': []} for i in range(concept_count)},
        'entities': {f'Q{i:03}': {'name': 'Andy', 'instanceOf': [f'C{i % concept_count:03}'],
                                'attributes': [], 'relations': []} for i in range(count)}})


def test_unique_lookup_lowers_a_copy_and_never_needs_gold_id():
    original = action('Andy')
    receipt = query_named_resources(backend(), named_resource_request(original))
    assert receipt['status'] == 'unique'
    lowered = lower_named_resource_action(original, receipt)
    assert lowered['args']['value'] == 'Q000' and lowered['args']['value_type'] == 'entity_reference'
    assert original == action('Andy')
    receipt['name'] = 'Different'
    with pytest.raises(ValueError):
        lower_named_resource_action(original, receipt)


@pytest.mark.parametrize('count,status', [(0, 'not_found'), (2, 'ambiguous'), (33, 'incomplete')])
def test_missing_ambiguous_and_first_page_never_become_filter_empty(count, status):
    b = backend(max(1, count)); a = action('Absent' if count == 0 else 'Andy')
    receipt = query_named_resources(b, named_resource_request(a))
    assert receipt['status'] == status
    with pytest.raises(ValueError):
        lower_named_resource_action(a, receipt)


def test_incomplete_transport_cannot_claim_uniqueness():
    class Incomplete:
        def public_named_reference_page(self, *args, **kwargs):
            return {'complete': False, 'candidates': [{'public_id': 'Q1', 'label': 'Andy'}]}
    receipt = query_named_resources(Incomplete(), named_resource_request(action('Andy')))
    assert receipt['status'] == 'incomplete' and not receipt['candidates']


def test_explicit_candidates_are_window_scoped_and_attestable():
    b = backend(33)
    request = {'name': 'Expand', 'args': {'catalog_scope': 'identities', 'name': 'Andy'}}
    receipt = query_named_resources(b, named_resource_request(request))
    row = observation([surface(field='relation', value_types=('entity_reference',))])
    row['shown_catalogs'] = {'names': {'identity_query': receipt}}
    f = EvidenceFrontierBuilder.from_observation_records(entries=[row], protocol_constants=frontier().protocol_constants)
    next_page = deepcopy(request); next_page['args']['after'] = receipt['next_after']
    assert authorize(next_page, f).allowed
    assert not authorize(next_page, frontier()).allowed
    selected = action('Q000', 'entity_reference')
    assert authorize(selected, f).allowed
    for public in (EvidenceFrontier.from_dict(f.to_dict(include_sources=False)), load_evidence_attestation(attest_evidence_frontier(f))):
        assert public.digest == f.digest
        assert authorize(selected, public).allowed
    row['compressed'] = True
    hidden = EvidenceFrontierBuilder.from_observation_records(entries=[row], visible_set_ids=['S0'], protocol_constants=f.protocol_constants)
    assert not hidden.identity_queries
    assert not authorize(selected, hidden).allowed


def test_kopl_concept_union_reads_all_pages_and_preserves_full_membership():
    b = backend(36, 36)
    a = action('College/University', 'class_name_set'); a['args']['attr'] = 'pred:instance_of'
    receipt = query_named_resources(b, named_resource_request(a))
    assert receipt['status'] == 'name_set' and len(receipt['resolved_ids']) == 36
    lowered = lower_named_resource_action(a, receipt)
    source = {'kind': 'entity_set', 'items': list(b.entities)}
    assert b._filter_result(source, a['args']) == b._filter_result(source, lowered['args'])
    assert len(b._filter_result(source, lowered['args'])['items']) == 36


def test_planner_uses_shared_explicit_query_only_when_ambiguous():
    b = backend(2)
    step = {'kind': 'filter', 'requires': ['S0'], 'filter': {'attr': 'relation', 'op': '==', 'value': 'Q001',
             'value_label': 'Andy', 'value_type': 'entity_reference', 'value_source': IdentityReference('Q001').to_dict()}}
    view = PlanExecutionView(resource_reference_mode='named_v1')
    materialized = PlanActionAdapter().materialize(step, view)
    assert materialized.wire_action == action('Andy')
    calls = []
    def query(request):
        calls.append(deepcopy(request)); return query_named_resources(b, request)
    plan = grounding_planner.plan(materialized.wire_action, frontier(), semantic_intent=materialized.semantic_intent, named_resource_query=query)
    assert plan.next_action == {'name': 'Expand', 'args': {'catalog_scope': 'identities', 'name': 'Andy'}}
    assert all('Q001' not in str(request) for request in calls)
    receipt = query_named_resources(b, named_resource_request(plan.next_action))
    view.identity_queries = {'page': receipt}
    selected = PlanActionAdapter().materialize(step, view)
    assert selected.wire_action['args']['value'] == 'Q001'
    assert selected.wire_action['args']['value_type'] == 'entity_reference'


def test_literal_person_name_and_dynamic_reference_are_not_rewritten():
    step = {'kind': 'matchfact', 'matchfact': {'from_set': 'S0', 'scope': 'qualifier', 'key': 'followed by',
                                             'value': 'Christina Aguilera', 'value_type': 'string'}}
    result = PlanActionAdapter().materialize(step, PlanExecutionView(resource_reference_mode='named_v1'))
    assert result.wire_action['args']['value_type'] == 'string'
    assert not named_resource_request(result.wire_action)


@pytest.mark.parametrize('bad', [
    {'name': 'Expand', 'args': {'catalog_scope': 'identities', 'name': 'Andy', 'category_ids': ['secret']}},
    {'name': 'Expand', 'args': {'catalog_scope': 'identities', 'after': 'Q1'}},
    {'name': 'ClassSet', 'args': {'type': 'Andy', 'value_type': 'entity_name'}},
])
def test_invalid_lookup_shapes_fail_closed(bad):
    with pytest.raises(ActionSchemaError):
        action_registry.validate_structure(bad)


def test_classset_names_use_same_lookup_and_offline_equivalence_gate():
    view = PlanExecutionView(resource_reference_mode='named_v1', label_for=lambda _: 'College/University')
    step = {'kind': 'classset', 'classset': {'type': 'C000'}}
    materialized = PlanActionAdapter().materialize(step, view)
    assert materialized.wire_action == {'name': 'ClassSet', 'args': {'type': 'College/University', 'value_type': 'class_name'}}
    f = frontier()
    plan = grounding_planner.plan(materialized.wire_action, f, semantic_intent=materialized.semantic_intent,
                                  named_resource_query=lambda request: query_named_resources(backend(), request))
    assert plan.ready, plan
    wrong = backend(); wrong.concepts['C001'] = wrong.concepts.pop('C000'); wrong._name_lower_to_ids['college/university'] = ['C001']
    rejected = grounding_planner.plan(materialized.wire_action, f, semantic_intent=materialized.semantic_intent,
                                      named_resource_query=lambda request: query_named_resources(wrong, request))
    assert rejected.reason == 'named_reference_identity_not_equivalent'


def test_global_field_role_is_not_current_result_membership():
    class Roles:
        def __init__(self): self.calls = []
        def public_named_reference_page(self, name, *, kind, field='', **kwargs):
            self.calls.append((name, kind, field, kwargs))
            rows = [{'public_id': 'm.target', 'label': name}, {'public_id': 'schema.definition', 'label': name}]
            return {'complete': True, 'candidates': rows[:1] if field else rows, 'has_more': False}
    b = Roles(); a = action()
    receipt = query_named_resources(b, named_resource_request(a))
    assert receipt['status'] == 'unique' and receipt['basis'] == 'global_property_object'
    assert receipt['resolved_ids'] == ['m.target']
    assert all('S0' not in str(call) for call in b.calls)
    assert lower_named_resource_action(a, receipt)['args']['value'] == 'm.target'


def test_unique_identity_still_resolves_when_field_has_no_edges():
    class NoEdges:
        def public_named_reference_page(self, name, *, kind, field='', **kwargs):
            assert not field, 'Unique identity must not depend on any matching edge.'
            return {'complete': True, 'candidates': [{'public_id': 'm.target', 'label': name}], 'has_more': False}
    receipt = query_named_resources(NoEdges(), named_resource_request(action()))
    assert receipt['status'] == 'unique' and receipt['basis'] == 'native_name'


def test_named_dataset_mode_survives_conversion_and_refuses_mixing():
    from tot.protocol.dataset_identity import with_schema_dataset_identity, DatasetIdentityGuard
    row = {'resource_reference_mode': 'named_v1'}
    chat = with_schema_dataset_identity(row, {'conversations': []})
    assert chat['resource_reference_mode'] == 'named_v1'
    guard = DatasetIdentityGuard(); guard.observe(chat)
    with pytest.raises(ValueError, match='resource_reference_mode_mismatch'):
        guard.observe({})


@pytest.mark.parametrize('malformed', [[], {}, ['entity_name']])
def test_malformed_type_never_crashes_the_name_reference_boundary(malformed):
    a = action(); a['args']['value_type'] = malformed
    assert named_resource_request(a) is None
    assert not authorize(a, frontier()).allowed


def test_kopl_name_set_keeps_original_native_spelling_semantics():
    b = KQAProGraphFuncs(kb_data={
        'concepts': {'Q1': {'name': 'Category', 'instanceOf': []}, 'Q2': {'name': 'category', 'instanceOf': []}},
        'entities': {'Q3': {'name': 'One', 'instanceOf': ['Q1'], 'attributes': [], 'relations': []},
                     'Q4': {'name': 'Two', 'instanceOf': ['Q2'], 'attributes': [], 'relations': []}}})
    a = action('Category', 'class_name_set'); a['args']['attr'] = 'pred:instance_of'
    receipt = query_named_resources(b, named_resource_request(a))
    assert receipt['resolved_ids'] == ['Q1']
    source = {'kind': 'entity_set', 'items': ['Q3', 'Q4']}
    assert b._filter_result(source, a['args']) == b._filter_result(source, lower_named_resource_action(a, receipt)['args'])

"""v2 full-scope denotation and offline acceptance boundaries."""
from copy import deepcopy
from dataclasses import replace
import pytest
from tests.test_named_resource_references import frontier, action, backend
from tests.test_fb_graph_funcs_filters import _build_gfunc
from tot.protocol.identity import SCOPED_NAME_FILTER_CONTRACT, normalize_resource_name, unique_public_selection, NAMED_REFERENCE_CONTRACT
from tot.protocol.grounding import grounding_planner
from tot.protocol.authorization import authorize
from tot.protocol.named_reference_validation import validate_scoped_filter_equivalence
from tot.planner.plan_actions import PlanActionAdapter, PlanExecutionView
from tot.protocol.intents import IdentityReference
from tot.agent.kqapro_graph_funcs import KQAProGraphFuncs


def scoped_frontier(**kwargs):
    f = frontier(**kwargs)
    return replace(f, protocol_constants={**f.protocol_constants, SCOPED_NAME_FILTER_CONTRACT: {'kind': 'protocol'}})


def materialized(identifier='Q001', label='Andy'):
    step = {'kind': 'filter', 'requires': ['S0'], 'filter': {'attr': 'relation', 'op': '==',
            'value': identifier, 'value_label': label, 'value_type': 'entity_reference',
            'value_source': IdentityReference(identifier).to_dict()}}
    view = PlanExecutionView(resource_reference_mode='named_v2', identity_queries={
        'candidates': {'name': label, 'kind': 'identities', 'candidates': [{'public_id': identifier}]}})
    return PlanActionAdapter().materialize(step, view)


def test_v2_teacher_keeps_name_even_when_gold_id_is_in_candidates():
    m = materialized()
    assert m.wire_action == action('Andy')
    assert m.semantic_intent.value_source.public_id == 'Q001'


def question_filter(question, label='Andy', mention='', **view_args):
    step = {'kind': 'filter', 'requires': ['S0'], 'filter': {
        'attr': 'relation', 'op': '==', 'value': 'Q001',
        'value_label': label, 'value_type': 'entity_reference',
        'value_source': IdentityReference('Q001', mention=mention).to_dict(),
    }}
    view = PlanExecutionView(question=question, starting_point_policy='retrieve_tree',
                             resource_reference_mode='named_v2', **view_args)
    before = deepcopy(step)
    result = PlanActionAdapter().materialize(step, view)
    assert step == before
    return result, view


@pytest.mark.parametrize('label,question,expected', [
    ('The Wiz', 'What character was played on the Wiz?', 'the Wiz'),
    ('President', 'Who was the president?', 'president'),
    ('Jacob Black', 'Who played Jacob Black?', 'Jacob Black'),
])
def test_query_start_filter_uses_actual_question_wording(label, question, expected):
    m, _ = question_filter(question, label)
    assert m.wire_action == action(expected)
    assert m.semantic_intent.value_source == IdentityReference('Q001', mention=expected)


def test_query_start_filter_prioritizes_explicit_mention_without_canonical_lookup():
    def forbidden(_):
        pytest.fail('An explicit question mention must not fetch a canonical name')
    m, _ = question_filter('Who played andy?', label='Different canonical label',
                           mention='ANDY', label_for=forbidden)
    assert m.wire_action == action('andy')


def test_query_start_filter_label_lookup_is_only_an_alignment_target():
    calls = []
    def label_for(identifier):
        calls.append(identifier)
        return 'Andy'
    m, _ = question_filter('Who played ANDY?', label='', label_for=label_for)
    assert calls == ['Q001'] and m.wire_action == action('ANDY')
    missing, _ = question_filter('Who played the character?', label='', label_for=label_for)
    assert missing.wire_action == action('Q001', 'entity_reference')
    assert missing.semantic_intent.value_source == IdentityReference('Q001')


@pytest.mark.parametrize('name_in_question', [False, True])
def test_existing_public_identity_remains_a_ready_original_filter(name_in_question):
    m, view = question_filter('Who played Andy?' if name_in_question else 'Who played the character?')
    public = replace(scoped_frontier(), entities={
        'Q001': {'kind': 'observation', 'observation_id': 'Opublic'},
    })
    selected = grounding_planner.choose_equivalent(
        (grounding_planner.plan(wire, public, semantic_intent=intent,
            scoped_filter_equivalence=lambda *_: {'complete': True, 'equivalent': False}), proof)
        for wire, intent, proof in m.action_options(view)
    )
    assert selected.ready and selected.next_action == action('Q001', 'entity_reference')


@pytest.mark.parametrize('complete,equivalent,ready', [
    (True, True, True), (True, False, False), (False, True, False),
])
def test_hidden_identity_cannot_bypass_full_named_filter_equivalence(complete, equivalent, ready):
    m, view = question_filter('Who played Andy?')
    options = list(m.action_options(view))
    assert options[0][0] == action('Q001', 'entity_reference')
    assert options[0][1].value_source == IdentityReference('Q001')
    assert not authorize(options[0][0], scoped_frontier()).allowed
    calls = []
    def compare(wire, identifier):
        calls.append((deepcopy(wire), identifier))
        return {'complete': complete, 'equivalent': equivalent}
    selected = grounding_planner.choose_equivalent(
        (grounding_planner.plan(wire, scoped_frontier(), semantic_intent=intent,
                               scoped_filter_equivalence=compare), proof)
        for wire, intent, proof in options
    )
    assert selected.ready == ready
    assert calls == [(action('Andy'), 'Q001')]
    if ready:
        assert selected.next_action == action('Andy')


def test_absent_question_name_never_creates_a_named_filter_for_hidden_identity():
    m, view = question_filter('Who played the character?')
    def forbidden(*_):
        pytest.fail('No canonical-name query or equivalence probe for an absent mention')
    selected = grounding_planner.choose_equivalent(
        (grounding_planner.plan(wire, scoped_frontier(), semantic_intent=intent,
            named_resource_query=forbidden, scoped_filter_equivalence=forbidden), proof)
        for wire, intent, proof in m.action_options(view)
    )
    assert not selected.ready and selected.next_action is None


def test_default_id_and_other_named_policies_keep_their_original_actions():
    m, _ = question_filter('Who played Andy?')
    step = {'kind': 'filter', 'requires': ['S0'], 'filter': {
        'attr': 'relation', 'op': '==', 'value': 'Q001', 'value_label': 'Andy',
        'value_type': 'entity_reference', 'value_source': IdentityReference('Q001').to_dict(),
    }}
    original = PlanActionAdapter().materialize(step, PlanExecutionView(starting_point_policy='retrieve_tree'))
    assert original.wire_action == action('Q001', 'entity_reference')
    named = PlanActionAdapter().materialize(step, PlanExecutionView(resource_reference_mode='named_v2'))
    assert named.wire_action == action('Andy')


def test_graph_agent_passes_question_through_its_single_execution_view():
    from types import SimpleNamespace
    from tot.agent.GraphAgent import GraphAgent
    agent = GraphAgent.__new__(GraphAgent)
    agent.question = 'Who played andy?'
    agent.resource_reference_mode = 'named_v2'
    agent.starting_point_policy = SimpleNamespace(name='retrieve_tree')
    agent.gfunc = SimpleNamespace()
    agent._build_evidence_frontier = lambda **_: SimpleNamespace(identity_queries={})
    view = agent._plan_action_execution_view({})
    assert view.question == agent.question and view.starting_point_policy == 'retrieve_tree'


def test_graph_transition_skips_named_equivalence_when_source_identity_is_public():
    from types import SimpleNamespace
    from tot.agent.GraphAgent import GraphAgent
    _, view = question_filter('Who played Andy?')
    public = replace(scoped_frontier(), entities={
        'Q001': {'kind': 'observation', 'observation_id': 'Opublic'},
    })
    def forbidden(*_):
        pytest.fail('A ready public-ID action must not run the later name equivalence probe')
    prepared = []
    def prepare(wire, *, st, semantic_intent):
        prepared.append(deepcopy(wire))
        return grounding_planner.plan(wire, public, semantic_intent=semantic_intent,
                                      scoped_filter_equivalence=forbidden)
    agent = SimpleNamespace(_plan_action_execution_view=lambda _: view,
                            offline_grounding_plan=prepare)
    step = {'kind': 'filter', 'requires': ['S0'], 'filter': {
        'attr': 'relation', 'op': '==', 'value': 'Q001', 'value_label': 'Andy',
        'value_type': 'entity_reference', 'value_source': IdentityReference('Q001').to_dict(),
    }}
    selected = GraphAgent.plan_next_transition(agent, step, {})
    assert selected.ready and selected.next_action == action('Q001', 'entity_reference')
    assert prepared == [action('Q001', 'entity_reference')]


@pytest.mark.parametrize('complete,equivalent,ready', [
    (True, True, True), (True, False, False), (False, True, False),
])
def test_lazy_graph_transition_still_checks_name_when_complete_set_identity_is_hidden(complete, equivalent, ready):
    from types import SimpleNamespace
    from tot.agent.GraphAgent import GraphAgent
    _, view = question_filter('Who played Andy?', members=lambda _: ('Q001',),
                             has_complete_set=lambda _: True)
    prepared, checked = [], []
    def compare(wire, identifier):
        checked.append((deepcopy(wire), identifier))
        return {'complete': complete, 'equivalent': equivalent}
    def prepare(wire, *, st, semantic_intent):
        prepared.append(deepcopy(wire))
        return grounding_planner.plan(wire, scoped_frontier(), semantic_intent=semantic_intent,
                                      scoped_filter_equivalence=compare)
    agent = SimpleNamespace(_plan_action_execution_view=lambda _: view,
                            offline_grounding_plan=prepare)
    step = {'kind': 'filter', 'requires': ['S0'], 'filter': {
        'attr': 'relation', 'op': '==', 'value': 'Q001', 'value_label': 'Andy',
        'value_type': 'entity_reference', 'value_source': IdentityReference('Q001').to_dict(),
    }}
    selected = GraphAgent.plan_next_transition(agent, step, {})
    assert selected.ready == ready
    assert prepared == [action('Q001', 'entity_reference'), action('Andy')]
    assert checked == [(action('Andy'), 'Q001')]
    if ready:
        assert selected.next_action == action('Andy')


@pytest.mark.parametrize('complete,equivalent,ready', [(True, True, True), (True, False, False), (False, True, False)])
def test_offline_gate_requires_full_scope_proof_but_never_global_identity_lookup(complete, equivalent, ready):
    m = materialized()
    def lookup(_):
        pytest.fail('Scoped predicates must not resolve a global identity')
    calls = []
    def compare(wire, source_id):
        calls.append((deepcopy(wire), source_id))
        return {'complete': complete, 'equivalent': equivalent}
    result = grounding_planner.plan(m.wire_action, scoped_frontier(), semantic_intent=m.semantic_intent,
                                    named_resource_query=lookup, scoped_filter_equivalence=compare)
    assert result.ready == ready
    assert calls == [(action('Andy'), 'Q001')]
    assert result.to_dict()['source_equivalence']['complete'] == complete
    # Runtime authorization has neither the source ID nor the comparison callback.
    assert authorize(action('Andy'), scoped_frontier()).allowed


def test_hidden_schema_does_not_trigger_oracle_equivalence_queries():
    m = materialized()
    def forbidden(*_): pytest.fail('No query before public schema authorization')
    result = grounding_planner.plan(m.wire_action, scoped_frontier(visible=False), semantic_intent=m.semantic_intent,
                                    scoped_filter_equivalence=forbidden)
    assert not result.ready


def test_same_name_candidates_are_not_disambiguation_evidence_for_classset():
    view = PlanExecutionView(resource_reference_mode='named_v2', label_for=lambda _: 'College/University')
    view.identity_queries = {'page': {'name': 'College/University', 'kind': 'classes', 'complete': True,
        'status': 'ambiguous', 'candidates': [{'public_id': 'C000'}, {'public_id': 'C001'}]}}
    m = PlanActionAdapter().materialize({'kind': 'classset', 'classset': {'type': 'C001'}}, view)
    assert m.wire_action['args']['value_type'] == 'class_name'
    f = replace(scoped_frontier(), identity_queries=view.identity_queries)
    result = grounding_planner.plan(m.wire_action, f, semantic_intent=m.semantic_intent,
        named_resource_query=lambda _: {**view.identity_queries['page'], 'page_complete': True})
    assert result.reason == 'named_reference_disambiguation_unproven'


def test_public_unique_selection_rejects_incomplete_pages_and_forged_status():
    query = {'contract': NAMED_REFERENCE_CONTRACT, 'name': 'Type', 'kind': 'classes', 'complete': True,
             'status': 'unique', 'resolved_ids': ['C1'], 'candidates': [{'public_id': 'C1'}]}
    assert unique_public_selection({'q': query}, 'Type', 'classes', 'C1')
    for override in ({'complete': False}, {'candidates': [{'public_id': 'C1'}, {'public_id': 'C2'}]}, {'resolved_ids': ['C2']}):
        assert not unique_public_selection({'q': {**query, **override}}, 'Type', 'classes', 'C1')


def fact_backend(count=40):
    # Global homonyms outside the source, plus multiple matches inside it.
    entities = {f'Q{i}': {'name': 'Denver', 'aliases': ['The  Kid'], 'instanceOf': [], 'attributes': [], 'relations': []}
                for i in range(count)}
    for i in range(count):
        entities[f'S{i}'] = {'name': f'Performance {i}', 'instanceOf': [], 'attributes': [], 'relations': [
            {'predicate': 'character', 'object': f'Q{i}', 'direction': 'forward', 'qualifiers': {}}]}
    entities['Sempty'] = {'name': 'No character', 'instanceOf': [], 'attributes': [], 'relations': []}
    return KQAProGraphFuncs(kb_data={'concepts': {'C0': {'name': 'Type', 'instanceOf': []}}, 'entities': entities})


def fact_filter(value='Denver', op='==', value_type='entity_name'):
    return {'name': 'Filter', 'args': {'from_set': 'S0', 'attr': 'rel:character', 'op': op, 'value': value, 'value_type': value_type}}


def test_complete_scope_retains_all_homonyms_aliases_and_handles_inequality():
    b = fact_backend()
    expr = {'op': 'ids', 'ids': [f'S{i}' for i in range(40)] + ['Sempty']}
    def run(a): return b.execute_setop_expr('Filter', a['args'], [expr], sample_limit=1)
    result = run(fact_filter('  dEnVeR\t'))
    assert result['exact_size'] == 40 and result['members_limited']
    assert len(b.complete_result_snapshot(result['backend_expr'])['items']) == 40
    assert run(fact_filter('THE\n KID'))['exact_size'] == 40
    assert run(fact_filter('Denver', '!='))['members'] == ['Sempty']
    assert run(fact_filter('not a name'))['exact_size'] == 0
    assert run(fact_filter('not a name', '!='))['exact_size'] == 41
    # Only current source matters, regardless of 39 outside homonyms.
    one = {'op': 'ids', 'ids': ['S0']}
    assert validate_scoped_filter_equivalence(b, fact_filter(), 'Q0', one)['equivalent']
    bad = validate_scoped_filter_equivalence(b, fact_filter(), 'Q0', expr)
    assert bad['complete'] and not bad['equivalent']
    assert bad['reason'] == 'named_filter_result_not_equivalent'


def test_freebase_schema_reference_equivalence_executes_typed_resource_semantics():
    rdf = pytest.importorskip('rdflib')
    ns = rdf.Namespace('http://rdf.freebase.com/ns/')
    store = rdf.Graph()
    for node, typ in [('m.a', 'example.primary_type'), ('m.b', 'example.homonym_type')]:
        store.add((ns[node], ns['type.object.type'], ns[typ]))
        store.add((ns[typ], ns['type.object.name'], rdf.Literal('Shared type', lang='en')))
    graph = _build_gfunc()
    graph._sparql_rows = lambda query: list(store.query(query))
    action = {'name': 'Filter', 'args': {'from_set': 'S0', 'attr': 'type.object.type',
        'op': '==', 'value': 'Shared type', 'value_type': 'entity_name'}}
    proof = validate_scoped_filter_equivalence(graph, action, 'example.primary_type',
        {'op': 'ids', 'ids': ['m.a']})
    assert proof['complete'] and proof['equivalent']
    homonyms = validate_scoped_filter_equivalence(graph, action, 'example.primary_type',
        {'op': 'ids', 'ids': ['m.a', 'm.b']})
    assert homonyms['complete'] and not homonyms['equivalent']


def test_equal_entities_with_different_facts_fail_acceptance():
    b = fact_backend(2)
    # Attach the second homonym to the same source. Entity output is identical,
    # but qualifier-bearing witnesses are different.
    fact = next(v for v in b._facts.values() if v.get('head') == 'S1' and v.get('kind') == 'relation')
    fid = next(k for k, v in b._facts.items() if v is fact)
    b._relation_facts['S0'].append(fid)
    proof = validate_scoped_filter_equivalence(b, fact_filter(), 'Q0', {'op': 'ids', 'ids': ['S0']})
    assert proof['complete'] and not proof['equivalent']


def test_freebase_predicate_keeps_mid_looking_names_as_names_and_uses_aliases():
    b = _build_gfunc()
    expr = {'op': 'filter', 'input': {'op': 'ids', 'ids': ['m.source']},
            'attr': 'film.performance.character', 'filter_op': '==', 'value': 'm.literal', 'value_type': 'entity_name'}
    where = b._backend_expr_where(expr)
    assert 'fb:common.topic.alias' in where and 'fb:type.object.name' in where
    assert 'fb:m.literal' not in where and '"m.literal"' in where
    assert 'LCASE(REPLACE' in where
    expr['filter_op'] = '!='
    assert 'FILTER NOT EXISTS' in b._backend_expr_where(expr)
    expr['filter_op'] = 'contains'
    with pytest.raises(ValueError): b._backend_expr_where(expr)


def test_unicode_lower_is_not_fuzzy_or_casefold():
    assert normalize_resource_name(' A\t B \n') == 'a b'
    assert normalize_resource_name('Straße') != normalize_resource_name('STRASSE')


def test_v1_v2_dataset_identity_cannot_mix():
    from tot.protocol.dataset_identity import DatasetIdentityGuard, with_schema_dataset_identity
    guard = DatasetIdentityGuard()
    row = with_schema_dataset_identity({'resource_reference_mode': 'named_v2'}, {'conversations': []})
    guard.observe(row)
    with pytest.raises(ValueError, match='resource_reference_mode_mismatch'):
        guard.observe({'resource_reference_mode': 'named_v1'})


from tests.test_freebase_path_comparison import backend as rdf_backend


def test_freebase_full_execution_and_symmetric_difference(rdf_backend):
    from rdflib import Namespace, Literal
    ns = Namespace('http://rdf.freebase.com/ns/')
    b = rdf_backend
    b.property_range_map['test.character'] = 'test.entity'
    ids = [f'm.performance{i}' for i in range(40)]
    for i, source in enumerate(ids):
        b.rdf_store.add((ns[source], ns['test.character'], ns[f'm.character{i}']))
        b.rdf_store.add((ns[f'm.character{i}'], ns['type.object.name'], Literal('  DeNvEr\tTown  ', lang='en')))
        b.rdf_store.add((ns[f'm.character{i}'], ns['common.topic.alias'], Literal('The Kid')))
    expr = {'op': 'ids', 'ids': ids + ['m.empty']}
    a = {'name': 'Filter', 'args': {'from_set': 'S0', 'attr': 'test.character', 'op': '==',
                                 'value': 'denver town', 'value_type': 'entity_name'}}
    result = b.execute_setop_expr('Filter', a['args'], [expr], sample_limit=1)
    assert result['status'] == 'ok' and result['members_limited'], result
    assert b.count_backend_expr(result['backend_expr'])['value'] == 40
    proof = validate_scoped_filter_equivalence(b, a, 'm.character0', expr)
    assert proof['complete'] and not proof['equivalent'], proof
    assert proof['difference_counts'] == [39, 0]
    proof = validate_scoped_filter_equivalence(b, a, 'm.character0', {'op': 'ids', 'ids': [ids[0]]})
    assert proof['complete'] and proof['equivalent'], proof
    for value, op, count in [('THE KID', '==', 40), ('absent', '==', 0), ('THE KID', '!=', 1), ('absent', '!=', 41)]:
        args = {**a['args'], 'value': value, 'op': op}
        result = b.execute_setop_expr('Filter', args, [expr], sample_limit=1)
        assert result['status'] in {'ok', 'empty'}, result
        assert b.count_backend_expr(result['backend_expr'])['value'] == count


def test_equivalence_cannot_pass_on_a_transport_failure(rdf_backend):
    b = rdf_backend
    b._sparql_rows = lambda _: []
    count = b.count_backend_expr({'op': 'ids', 'ids': ['m.a']})
    assert count['status'] != 'ok' and count['value'] is None

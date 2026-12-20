"""Native candidates use the real public navigation and branch lifecycle."""
import copy
import json

import pytest

from tests.test_schema_graphagent_v2 import agent_state, _commit_observation, _authorization
from tot.agent.kqapro_graph_funcs import KQAProGraphFuncs
from tot.protocol.catalog import SchemaScope
from tot.protocol.evidence import EvidenceFrontierBuilder, EvidenceFrontier, attest_evidence_frontier, load_evidence_attestation
from tot.protocol.grounding import GroundingPlanner
from tot.protocol.identity import (
    IdentityProposalIndex, collect_identity_candidates, identity_candidate_catalog,
    render_identity_candidates, resolve_public_identity, PublicIdentity,
)
from tot.protocol.schema_display import render_schema_frontier


def native_backend(count=25):
    return KQAProGraphFuncs(kb_data={"concepts": {"C": {"name": "place", "instanceOf": []}},
        "entities": {f"Q{index:03}": {"name": "City", "aliases": ["NYC"] if index == 0 else [],
                     "instanceOf": ["C"], "attributes": [], "relations": []} for index in range(count)}})


def install_catalog(agent, state, records):
    agent._identity_candidate_catalog = identity_candidate_catalog(records)
    agent._identity_catalog_records = {row['public_id']: row for row in records}
    scope = SchemaScope('catalog', 'identity_candidates')
    surface = agent._schema_surface({}, scope)
    initial = {}
    agent._record_schema_surface(surface, evidence=initial)
    agent._schema_catalog_initial_records = initial['shown_catalogs']
    agent._class_pool_prompt_block = '\n'.join(render_schema_frontier(surface['schema_frontier']))
    return scope


def test_alias_catalog_closes_native_name_group_but_hidden_members_grant_no_authority(agent_state):
    agent, state = agent_state
    backend = native_backend()
    first = backend.public_identity_candidates('Where is NYC?', limit=2)
    assert first['candidates'][0]['name_lookup_complete'] is False
    records = collect_identity_candidates(backend, 'Where is NYC?', first, read_page_size=3)
    assert len(records) == 25
    scope = install_catalog(agent, state, records)
    action = {'name': 'Project', 'args': {'source': 'named_entities', 'name': 'City'}}
    assert not _authorization(agent, state, action).allowed
    assert not agent.evidence_frontier(st=state).entities
    snapshot_state, snapshot_runtime = copy.deepcopy(state), agent._snapshot_expand_runtime_state()
    steps = []
    while not _authorization(agent, state, action).allowed:
        plan = GroundingPlanner().plan(action, agent.evidence_frontier(st=state),
                                       catalog_navigator=lambda wire: agent.build_catalog_navigation_probe(wire, st=state))
        assert plan.status == 'prerequisites', plan
        expand = plan.next_action
        assert expand['args']['catalog_scope'] == scope.id
        assert _authorization(agent, state, expand).allowed
        from tot.protocol.schema_transitions import build_schema_transition, complete_schema_transition
        with pytest.raises(ValueError, match="taxonomy_digest_mismatch"):
            build_schema_transition(plan, semantic_step_id="city", frontier_before=agent.evidence_frontier(st=state),
                                    action=expand, taxonomy=agent._schema_navigator().taxonomy)
        envelope = build_schema_transition(plan, semantic_step_id="city", frontier_before=agent.evidence_frontier(st=state),
                                           action=expand, taxonomy=agent._schema_navigator().taxonomy,
                                           scope_taxonomies=agent.schema_scope_taxonomies())
        agent._step_no += 1
        agent._evidence_reset_for_step(agent._step_no)
        text = agent._handle_expand_action(expand, state)[0]
        _commit_observation(agent, state, text, expand)
        agent._post_action_relation_expand_compress(expand, state)
        completed = complete_schema_transition(envelope, frontier_after=agent.evidence_frontier(st=state), success=True,
                                               taxonomy=agent._schema_navigator().taxonomy,
                                               scope_taxonomies=agent.schema_scope_taxonomies())
        assert complete_schema_transition(envelope)['scope_taxonomy_digests'] == envelope['scope_taxonomy_digests']
        assert completed['schema_after']['catalog:identity_candidates']['taxonomy_digest'] == agent._identity_candidate_catalog[0].taxonomy.digest
        with pytest.raises(ValueError, match="scope_taxonomy_digest_mismatch"):
            complete_schema_transition(envelope, success=True, taxonomy=agent._schema_navigator().taxonomy)
        steps.append(expand)
        assert len(steps) < 15
    assert len(steps) > 1
    frontier = agent.evidence_frontier(st=state)
    assert len(frontier.entities) == 25
    assert frontier.resolve_identity_name_lookup('City')
    for public in (EvidenceFrontier.from_dict(frontier.to_dict(include_sources=False)),
                   load_evidence_attestation(attest_evidence_frontier(frontier))):
        assert public.digest == frontier.digest
        assert public.resolve_identity_name_lookup('City')
    changed = copy.deepcopy(frontier)
    for source in changed.entities.values():
        source['identity']['name_lookup_complete'] = False
    assert changed.digest != frontier.digest
    assert frontier.resolve({'kind': 'value', 'value': 'City', 'datatype': 'string',
                             'allowed_sources': ['question', 'observation']}) is None
    state.clear(); state.update(snapshot_state)
    agent._restore_expand_runtime_state(snapshot_runtime)
    assert not _authorization(agent, state, action).allowed
    assert not agent.evidence_frontier(st=state).entities


def test_candidate_metadata_cannot_grant_hidden_id_or_false_name_completeness(agent_state):
    agent, state = agent_state
    backend = native_backend(2)
    records = collect_identity_candidates(backend, 'City', backend.public_identity_candidates('City', limit=2))
    scope = install_catalog(agent, state, records)
    original = agent._schema_catalog_initial_records[scope.id]
    for mutation in ('hidden_id', 'count'):
        record = copy.deepcopy(original)
        if mutation == 'hidden_id':
            record['identity_candidates'][0]['public_id'] = 'Qsecret'
        else:
            record['identity_candidates'][0]['canonical_name_count'] = 1
        with pytest.raises(ValueError, match='identity_candidate_'):
            EvidenceFrontierBuilder.from_observation_records(entries=[{'shown_catalogs': {scope.id: record}}])


def test_lexical_proposals_preserve_native_names_and_do_not_resolve_equivalence():
    index = IdentityProposalIndex(['New York City', 'Caribbean', 'Academy Awards', 'Cleveland Cavaliers',
                                   'Catholic Church', 'Clary Fray', 'Preparatory school', 'businessperson', "Shaquille O'Neal"])
    cases = [('NYC', 'New York City', 'acronym'), ('Carribean', 'Caribbean', 'spelling'),
             ('Academy Award', 'Academy Awards', 'spelling'), ('Cleveland Cavaiiers', 'Cleveland Cavaliers', 'spelling'),
             ('Catholic', 'Catholic Church', 'name_fragment'), ('Clary', 'Clary Fray', 'name_fragment'),
             ('prep school', 'Preparatory school', 'word_prefix'), ('businessman', 'businessperson', 'word_stem'),
             ("Shaquille O’Neal", "Shaquille O'Neal", 'normalized_spelling')]
    for mention, native, basis in cases:
        assert any(row['native_name'] == native and row['basis'] == basis for row in index.propose(mention)), (mention, index.propose(mention))
        assert resolve_public_identity(mention, [PublicIdentity('Q1', native)]).status == 'not_found'


def test_compact_candidates_keep_all_native_metadata_and_proposal_basis():
    backend = native_backend(2)
    records = collect_identity_candidates(backend, 'City', backend.public_identity_candidates('City', limit=2))
    before = copy.deepcopy(records)
    text = render_identity_candidates(records)
    payload = json.loads(text.splitlines()[-2])
    restored = [{**payload['defaults'], **row} for row in payload['candidates']]
    for old, new in zip(records, restored):
        assert all(new.get(key, [] if isinstance(value, list) else '') == value for key, value in old.items() if key != 'source_digest')
    assert records == before
    assert text.count('canonical_name_count') == 1


def test_failed_continuation_cannot_publish_a_complete_catalog():
    class Backend:
        def public_identity_candidate_page(self, names, *, limit, after_id):
            if after_id:
                return {'complete': False, 'candidates': []}
            return {'complete': True, 'candidates': [], 'has_more': True, 'next_after': 'Q1'}
    with pytest.raises(ValueError, match='page_incomplete'):
        collect_identity_candidates(Backend(), 'City', {'groups': [{'native_names': ['City']}]})


def test_native_name_lookup_covers_concept_nodes_and_entity_homonyms():
    backend = KQAProGraphFuncs(kb_data={
        "concepts": {"C": {"name": "Academy Awards", "instanceOf": []}},
        "entities": {"Q1": {"name": "Academy Awards", "instanceOf": [], "attributes": [], "relations": []}}})
    receipt = backend.public_identity_candidates("Academy Awards", limit=1)
    assert len(receipt["candidates"]) == 1 and not receipt["candidates"][0]["name_lookup_complete"]
    records = collect_identity_candidates(backend, "Academy Award", receipt)
    assert {row['public_id'] for row in records} == {'C','Q1'}
    assert {row['node_kind'] for row in records} == {'concept','entity'}
    from tot.protocol.identity import disclosed_identity_candidates
    assert all(row['name_lookup_complete'] for row in disclosed_identity_candidates(records))
    assert any(row['native_name'] == 'Academy Awards' for row in backend.public_identity_proposals('Academy Award'))

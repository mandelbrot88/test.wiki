print("hello")
class HumanAgent(object):
    ''' A human agent for Leduc Holdem. It can be used to play against trained models
    '''

    def __init__(self, num_actions):
        ''' Initilize the human agent
        Args:
            num_actions (int): the size of the ouput action space
        '''
        self.use_raw = True
        self.num_actions = num_actions

    @staticmethod
    def step(state):
        ''' Human agent will display the state and make decisions through interfaces
        Args:
            state (dict): A dictionary that represents the current state
        Returns:
            action (int): The action decided by human
        '''
        #_print_state(state['raw_obs'], state['action_record'])
        action = int(input('>> You choose action (integer): '))
        #while action < 0 or action >= len(state['legal_actions']):
        #    print('Action illegel...')
        #    action = int(input('>> Re-choose action (integer): '))
        #return state['raw_legal_actions'][action]
        return action

    def eval_step(self, state):
        ''' Predict the action given the curent state for evaluation. The same to step here.
        Args:
            state (numpy.array): an numpy array that represents the current state
        Returns:
            action (int): the action predicted (randomly chosen) by the random agent
        '''
        return self.step(state), {}


class CFRAgent(object):
    ''' A human agent for Leduc Holdem. It can be used to play against trained models
    '''

    def __init__(self, game, num_actions):
        ''' Initilize the human agent
        Args:
            num_actions (int): the size of the ouput action space
        '''
        self.use_raw = True
        self.num_actions = num_actions
        self.game = game
        self.path = "/home/user/projects/rebtest/hotest/holder/exps/adhoc/2022-08-03T10:06:36.534425/c02_selfplay/hunl_sp_debug@data.train_batch_size@3_fbe0e7af7d9e7239/ckpt/epoch10.net"
        self.max_depth = int(2)
        self.params = SubgameSolvingParams
        self.seed = 0
        self.root_only = False
        self._beliefs = [
            np.ones(shape=(self.game.num_hands,)) * 1 / self.game.num_hands
            for _ in range(self.game.num_players)
        ]
    @staticmethod
    def step(self, game, state):
        ''' Human agent will display the state and make decisions through interfaces
        Args:
            state (dict): A dictionary that represents the current state
        Returns:
            action (int): The action decided by human
        '''
        print("old _beliefs", self._beliefs)
        net = create_torch_net(self.path, "cpu")
        print("net", net)
        self.params.num_iters = 32
        self.params.linear_update =True
        self.params.dcfr = False
        self.params.max_depth = 2
        this_tree = unroll_tree(game=game, root=state, max_depth=self.max_depth, is_subgame=False)
        print("this_tree len", len(this_tree))
        #strategy = compute_sampled_strategy_recursive_to_leaf(game=game, subgame_params=self.params, net=self.net, seed=self.seed, root_only=self.root_only)
        #print("strategy", strategy)
        random.seed(self.seed)
        # emulate linear weigting: choose only even iterations
        iteration_weights: List[float] = []
        for i in range(self.params.num_iters):
            iteration_weights.append(0. if i % 2 else i / 2 + 1)
        print("iteration_weights", iteration_weights)

        def solver_builder(
                game: Game, node_id: int, state: PartialPublicState, beliefs: Pair
        ) -> ISubgameSolver:
            #act_iteration = sampling(unnormed_probs=iteration_weights)
            #print("act_iteration", act_iteration)
            params = copy(self.params)
            params.num_iters = 2
            if self.root_only and (node_id != 0):
                params.max_depth = int(1e5)
            return build_solver(
                game=game,
                params=params,
                root=state,
                beliefs=beliefs,
                net=net
            )
        print("solver_builder", solver_builder)
        strategy: TreeStrategy = init_nd(
            shape=(len(this_tree), game.num_hands, game.num_actions),
            value=0
        )
        #print("strategy", strategy)
        sample_strategy, pbs, new_beliefs = compute_strategy_recursive_to_leaf_for_test(
            game=game,
            tree=this_tree,
            node_id=0,
            beliefs=self._beliefs,
            solver_builder=solver_builder,
            use_samplig_strategy=True,
            p_strategy=strategy
        )

        path: List[Tuple[int, Action]] = []
        root_id = 0

        print("sample_strategy", sample_strategy[root_id])
        print("new_beliefs", new_beliefs)
        beliefs = self._beliefs[state.player_id]
        print("beliefs", beliefs)
        hand = sampling(unnormed_probs=beliefs)
        print("hand", hand)
        policy = sample_strategy[root_id, hand]
        action = sampling(unnormed_probs=policy)
        print("action", action)


        path.append((root_id, action))
        print("path", path)
        for node_id, action in path:
            feasible_actions = self.game.get_feasible_actions(
                state=state
            )
            feasible_actions_ = [
                action for action, is_feasible in enumerate(feasible_actions)
                if is_feasible
            ]
            policy_b = pbs[node_id]
            print("policy_b", policy_b)
            self._beliefs[state.player_id] *= policy_b[:, action]
            _normalize_beliefs_inplace(
                p_beliefs=self._beliefs[state.player_id]
            )
            print("new self._beliefs", self._beliefs)
            child_node_id = this_tree[node_id].children_begin \
                + feasible_actions_.index(action)
            print("child_node_id", child_node_id)
            state = this_tree[child_node_id].state
            print("state", state)
        return action


    def eval_step(self, state):
        ''' Predict the action given the curent state for evaluation. The same to step here.
        Args:
            state (numpy.array): an numpy array that represents the current state
        Returns:
            action (int): the action predicted (randomly chosen) by the random agent
        '''
        return self.step(state), {}

human_agent = HumanAgent(9)

game: Game = Game(
            num_hole_cards=2,
            num_deck_cards=52,
            stack_size=200,
            small_blind=1,
            big_blind=2,
            max_raise_times=10,
            raise_ratios=[0.333, 0.5, 0.667, 1, 1.5, 2]
        )
cfr_agent = CFRAgent(game, 9)
state = game.get_initial_state()
print("state", state)


while not game.is_terminal(state):
    print(">> Start a new game")
    print('===============     Human Agent    ===============')

    #trajectories, payoffs = env.run(is_training=False)
    act = human_agent.step(state)
    new_state = game.act(state, act)
    print("new_state", new_state)
    print('===============     CFR Agent    ===============')
    cfr_act = cfr_agent.step(cfr_agent, game, new_state)
    _state_cfr = game.act(new_state, cfr_act)
    print("_state_cfr", _state_cfr)
    state = _state_cfr


    # If the human does not take the final action, we need to
    # print other players action
    #final_state = trajectories[0][-1]
    #action_record = final_state['action_record']
    #state = final_state['raw_obs']
    #_action_list = []
    #for i in range(1, len(action_record)+1):
    #    if action_record[-i][0] == state['current_player']:
    #        break
    #    _action_list.insert(0, action_record[-i])
    #for pair in _action_list:
    #    print('>> Player', pair[0], 'chooses', pair[1])

    # Let's take a look at what the agent card is
    #print_card(env.get_perfect_information()['hand_cards'][1])

    print('===============     Result     ===============')
    #if payoffs[0] > 0:
    #    print('You win {} chips!'.format(payoffs[0]))
    #elif payoffs[0] == 0:
    #    print('It is a tie.')
    #else:
    #    print('You lose {Y90u43p253} chips!'.format(-payoffs[0]))
    print('')

    #input("Press any key to continue...")
	    game: Game,
    tree: Tree,
    node_id: int,
    beliefs: Pair,
    solver_builder: SubgameSolverBuilder,
    use_samplig_strategy: bool,
    p_strategy: TreeStrategy
) -> None:
    node = tree[node_id]
    print("compute_strategy node: ", node)
    state = node.state
    print("compute_strategy state: ", state)
    if game.is_terminal(state):
        return
    solver: ISubgameSolver = solver_builder(game, node_id, state, beliefs)
    solver.multistep()
    # tree traversal queue storing tuples:
    # (full_node_id, partial_node_id, unnormalized beliefs at the node)
    # do BFS traversal, for each node:
    # - copy the policy from the partial (solver) tree to strategy
    # - add children to the queue with proper believes
    # - for non-termial leaves of the solver tree, do a recursive call
    traversal_queue = deque()
    traversal_queue.append((node_id, 0, beliefs))
    print("compute_strategy traversal_queue: ", traversal_queue)
    partial_strategy: TreeStrategy = \
        solver.get_sampling_strategy() if use_samplig_strategy \
        else solver.get_strategy()
    #print("compute_strategy partial_strategy: ", partial_strategy)
    partial_belief_strategy: TreeStrategy = \
        solver.get_belief_propogation_strategy() if use_samplig_strategy \
        else solver.get_strategy()
    #print("compute_strategy partial_belief_strategy: ", partial_belief_strategy)
    partial_tree = solver.get_tree()
    while len(traversal_queue) > 0:
        full_node_id, partial_node_id, node_reaches = traversal_queue.popleft()
        p_strategy[full_node_id] = partial_strategy[partial_node_id]
        print("compute_strategy p_strategy[full_node_id]: ", p_strategy[full_node_id])
        full_node = tree[full_node_id]
        partial_node = partial_tree[partial_node_id]
        assert (partial_node.num_children == 0) \
            or (partial_node.num_children == full_node.num_children)
        assert partial_node.state == full_node.state
        feasible_actions = game.get_feasible_actions(state=full_node.state)
        offset = 0
        for action, is_feasible in enumerate(feasible_actions):
            if is_feasible:
                child_reaches = deepcopy(node_reaches)
                print("compute_strategy child_reaches[0]: ", child_reaches[0])
                print("compute_strategy child_reaches[1]: ", child_reaches[1])
                pid = full_node.state.player_id
                print("compute_strategy pid: ", pid)
                print("compute_strategy action: ", action)
                child_reaches[pid] *= \
                    partial_belief_strategy[partial_node_id, :, action]
                print("compute_strategy child_reaches new: ", child_reaches)
                traversal_queue.append((
                    full_node.children_begin + offset,
                    partial_node.children_begin + offset,
                    child_reaches
                ))
        #if (partial_node.num_children == 0) and (full_node.num_children != 0):
        _normalize_beliefs_inplace(p_beliefs=node_reaches[game.PLAYER1])
        _normalize_beliefs_inplace(p_beliefs=node_reaches[game.PLAYER2])
        return p_strategy, partial_belief_strategy, node_reaches
            #_compute_strategy_recursive_to_leaf(
            #    game=game,
            #    tree=tree,
            #    node_id=full_node_id,
            #    beliefs=node_reaches,
            #    solver_builder=solver_builder,
            #    use_samplig_strategy=use_samplig_strategy,
            #    p_strategy=p_strategy
            #)
	

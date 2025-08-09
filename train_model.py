import neat
import numpy as np
import random
from absl import flags
import sys

FLAGS = flags.FLAGS
if not FLAGS.is_parsed():
    FLAGS(sys.argv)

from pysc2.env import sc2_env
from pysc2.lib import actions, features, units

# Constants
_PLAYER_RELATIVE = features.SCREEN_FEATURES.player_relative.index
_UNIT_TYPE = features.SCREEN_FEATURES.unit_type.index
_SELECTED = features.SCREEN_FEATURES.selected.index
_NEUTRAL = 3
_PLAYER_SELF = 1
_MOVE_SCREEN = actions.FUNCTIONS.Move_screen.id
_SELECT_ARMY = actions.FUNCTIONS.select_army.id
_NOT_QUEUED = [0]
_NO_OP = actions.FUNCTIONS.no_op.id


class NeatAgent:
    def __init__(self, genome, config):
        self.genome = genome
        self.net = neat.nn.FeedForwardNetwork.create(genome, config)
        self.selected = False
        self.fitness = 0
        self.previous_reward = 0
        self.steps_without_reward = 0
        self.movement_cooldown = 0  # Cooldown entre les mouvements
        self.last_position = None  # Dernière position connue
        self.movement_history = []  # Historique des mouvements pour éviter la répétition
        self.exploration_rate = 0.2  # Taux d'exploration initial
        self.min_exploration = 0.05  # Taux minimal d'exploration
        self.exploration_decay = 0.995  # Décroissance du taux d'exploration

    def reset(self):
        self.selected = False
        self.fitness = 0
        self.previous_reward = 0
        self.steps_without_reward = 0
        self.movement_cooldown = 0
        self.last_position = None
        self.movement_history = []

    def get_enhanced_features(self, obs):
        screen = obs.observation.feature_screen
        player_relative = screen[_PLAYER_RELATIVE]
        unit_type = screen[_UNIT_TYPE]
        selected = screen[_SELECTED]

        # 1. Position des minéraux
        mineral_coords = np.argwhere(player_relative == _NEUTRAL)
        if len(mineral_coords) == 0:
            mineral_x, mineral_y = 42, 42  # Centre de l'écran
            mineral_distance = 1.0
        else:
            mineral_y, mineral_x = np.mean(mineral_coords, axis=0)
            mineral_distance = np.min(np.linalg.norm(mineral_coords - [42, 42], axis=1)) / 84

        # 2. Position des unités sélectionnées
        selected_coords = np.argwhere(selected == 1)
        if len(selected_coords) == 0:
            unit_x, unit_y = 42, 42
        else:
            unit_y, unit_x = np.mean(selected_coords, axis=0)

        # 3. Distance entre unité et minéral le plus proche
        if len(mineral_coords) > 0 and len(selected_coords) > 0:
            distances = []
            for unit_pos in selected_coords:
                unit_distances = np.linalg.norm(mineral_coords - unit_pos, axis=1)
                distances.append(np.min(unit_distances))
            closest_mineral_distance = np.min(distances) / 84
        else:
            closest_mineral_distance = 1.0

        # 4. Détection des bords (pour éviter de rester coincé)
        edge_proximity = 0.0
        if len(selected_coords) > 0:
            avg_unit_y, avg_unit_x = np.mean(selected_coords, axis=0)
            dist_to_edges = [avg_unit_x, avg_unit_y, 83 - avg_unit_x, 83 - avg_unit_y]
            edge_proximity = 1.0 - (min(dist_to_edges) / 42)

        # 5. Nombre de minéraux visibles
        mineral_count = len(mineral_coords) / 100.0

        return [
            mineral_x / 84,  # 0: Position X du minéral moyen
            mineral_y / 84,  # 1: Position Y du minéral moyen
            unit_x / 84,  # 2: Position X de l'unité
            unit_y / 84,  # 3: Position Y de l'unité
            mineral_distance,  # 4: Distance au centre des minéraux
            closest_mineral_distance,  # 5: Distance au minéral le plus proche
            edge_proximity,  # 6: Proximité des bords
            mineral_count,  # 7: Nombre de minéraux visibles
            float(len(selected_coords) > 0),  # 8: Y a-t-il des unités sélectionnées?
        ]

    def is_unit_moving(self, obs):
        # Vérifie si l'unité est toujours en mouvement
        selected_coords = np.argwhere(obs.observation.feature_screen[_SELECTED] == 1)
        if len(selected_coords) == 0:
            return False

        current_pos = tuple(np.mean(selected_coords, axis=0))

        if self.last_position is None:
            self.last_position = current_pos
            return False

        # Si la position a changé de moins de 2 pixels, on considère que l'unité est arrêtée
        distance = np.linalg.norm(np.array(current_pos) - np.array(self.last_position))
        self.last_position = current_pos
        return distance > 2

    def step(self, obs):
        # Sélection de l'armée si pas encore fait
        if not self.selected and _SELECT_ARMY in obs.observation.available_actions:
            self.selected = True
            return actions.FunctionCall(_SELECT_ARMY, [[0]])

        # Décrémente le cooldown
        if self.movement_cooldown > 0:
            self.movement_cooldown -= 1
            return actions.FunctionCall(_NO_OP, [])

        # Vérifie si l'unité est encore en mouvement
        if self.is_unit_moving(obs):
            return actions.FunctionCall(_NO_OP, [])

        # Obtenir les features améliorées
        inputs = self.get_enhanced_features(obs)

        # Exploration adaptative
        if random.random() < self.exploration_rate:
            margin = 3  # Marges moins strictes
            x = random.randint(margin, 84 - margin)
            y = random.randint(margin, 84 - margin)
            self.exploration_rate = max(self.min_exploration,
                                        self.exploration_rate * self.exploration_decay)
        else:
            output = self.net.activate(inputs)

            # Plus de bruit pour encourager l'exploration
            noise_factor = 0.15  # Augmenté pour plus de diversité
            output[0] += random.uniform(-noise_factor, noise_factor)
            output[1] += random.uniform(-noise_factor, noise_factor)

            # Conversion en coordonnées écran avec marges réduites
            margin = 3  # Marges moins strictes
            x = int(np.clip(output[0], 0, 1) * (84 - 2 * margin) + margin)
            y = int(np.clip(output[1], 0, 1) * (84 - 2 * margin) + margin)

        # Bonus de récompense pour l'exploration de nouvelles zones
        current_pos = (x, y)
        if current_pos not in self.movement_history:
            self.fitness += 0.1  # Petit bonus pour explorer de nouvelles zones

        # Système anti-répétition amélioré
        self.movement_history.append(current_pos)

        # Garder seulement les 10 derniers mouvements
        if len(self.movement_history) > 10:
            self.movement_history.pop(0)

        # Si les 5 derniers mouvements sont trop similaires
        if len(self.movement_history) >= 5:
            recent_moves = self.movement_history[-5:]
            if all(abs(move[0] - current_pos[0]) < 5 and abs(move[1] - current_pos[1]) < 5
                   for move in recent_moves):
                # Force un mouvement plus loin
                x += random.randint(-20, 20)
                y += random.randint(-20, 20)
                x = np.clip(x, margin, 84 - margin)
                y = np.clip(y, margin, 84 - margin)

        # Après avoir calculé x et y, ajoute un cooldown
        self.movement_cooldown = 3  # Attend 3 steps avant le prochain mouvement

        if _MOVE_SCREEN in obs.observation.available_actions:
            return actions.FunctionCall(_MOVE_SCREEN, [_NOT_QUEUED, [x, y]])

        return actions.FunctionCall(_NO_OP, [])


def eval_genomes(genomes, config):
    # Paramètres d'évaluation améliorés
    game_steps_per_episode = 1500  # Plus de temps pour explorer
    step_mul = 12  # Augmenté pour donner plus de temps entre les actions

    with sc2_env.SC2Env(
            map_name="CollectMineralShards",
            players=[sc2_env.Agent(sc2_env.Race.terran)],
            agent_interface_format=features.AgentInterfaceFormat(
                feature_dimensions=features.Dimensions(screen=84, minimap=64),
                use_feature_units=False,
            ),
            step_mul=step_mul,
            game_steps_per_episode=game_steps_per_episode,
            visualize=False,
    ) as env:
        for genome_id, genome in genomes:
            agent = NeatAgent(genome, config)
            agent.reset()

            timesteps = env.reset()
            total_reward = 0
            step_count = 0
            stuck_penalty = 0
            done = False

            while not done:
                action = agent.step(timesteps[0])
                inputs = agent.get_enhanced_features(timesteps[0])
                edge_proximity = inputs[5]

                # Pénalité edge beaucoup plus douce
                if edge_proximity > 0.95:  # Seuil plus strict pour déclencher
                    stuck_penalty += 0.01  # Pénalité beaucoup plus légère

                timesteps = env.step([action])
                current_reward = timesteps[0].reward
                total_reward += current_reward
                step_count += 1

                # Pénalité inactivité plus tolérante
                if current_reward == agent.previous_reward:
                    agent.steps_without_reward += 1
                    if agent.steps_without_reward > 100:  # Plus de tolérance
                        stuck_penalty += 0.02  # Pénalité plus légère
                else:
                    agent.steps_without_reward = 0

                agent.previous_reward = current_reward
                done = timesteps[0].last()

            # Système de fitness repensé pour être plus positif
            efficiency_bonus = total_reward / max(step_count, 1) * 50  # Bonus modéré
            base_fitness = total_reward * 2  # Doubler l'importance de la récompense

            genome.fitness = base_fitness + efficiency_bonus - stuck_penalty

            print(
                f"[{genome_id}] Reward: {total_reward:.2f}, Efficiency: {efficiency_bonus:.2f}, Penalty: {stuck_penalty:.2f}, Fitness: {genome.fitness:.2f}")


def run_neat(config_file):
    config = neat.Config(
        neat.DefaultGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        config_file,
    )

    population = neat.Population(config)
    population.add_reporter(neat.StdOutReporter(True))
    population.add_reporter(neat.StatisticsReporter())

    winner = population.run(eval_genomes, 50)
    print("Best genome:", winner)

    # Sauvegarder le meilleur génome
    import pickle
    with open('best_genome.pkl', 'wb') as f:
        pickle.dump(winner, f)
    print("Meilleur génome sauvegardé dans best_genome.pkl")


if __name__ == "__main__":
    run_neat("neat_config.txt")
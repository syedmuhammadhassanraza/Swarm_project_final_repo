# ACO Report Notes (draft)

## Algorithm overview
Ant Colony Optimization is a population-based metaheuristic inspired by the way ants use pheromone trails to discover routes. Each artificial ant constructs a path by selecting among feasible neighboring nodes. The probability of choosing an edge increases with its pheromone level and decreases with its estimated travel cost.

## Transition rule
For a feasible next node j from current node i:

P(i,j) = [tau(i,j)^alpha * eta(i,j)^beta] / sum_k [tau(i,k)^alpha * eta(i,k)^beta]

where tau is pheromone, eta is inverse edge cost, alpha controls pheromone influence, and beta controls heuristic influence.

## Pheromone update
First evaporate pheromone on every edge:
tau(i,j) = (1-rho) * tau(i,j)

Then each valid ant deposits an amount proportional to Q / route_cost on the edges it used.

## Dynamic traffic
When traffic changes, edge costs are recalculated. The dynamic solver preserves most pheromone information while moving a configurable fraction back toward the initial pheromone level. This reduces dependence on routes that may no longer be efficient.

## Experimental fairness
All algorithms should receive identical graph snapshots, source/destination pairs, blocked-road states, and edge-cost units. Report mean and standard deviation over repeated seeds, not only the best run.

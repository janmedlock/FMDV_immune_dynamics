import pandas

immune_statuses = (
    'maternal_immunity', 'susceptible',
    'infectious', 'carrier_1', 'carrier_2',
    'recovered', 'lost_immunity'
)

dtype = pandas.CategoricalDtype(immune_statuses, ordered=True)

# The immune statuses that are infected, i.e. have pathogen
#infected = frozenset({'exposed', 'infectious', 'carrier'})
infected = frozenset({'infectious', 'carrier_1', 'carrier_2'})
assert infected.issubset(immune_statuses)

# The immune status of mothers that have offspring into 'maternal_immunity'.
# Mothers with all other immune statues have offspring into 'susceptible'.
have_offspring_to_maternal_immunity = frozenset({
    'carrier_1',
    'carrier_2',
    'recovered', 
})
assert have_offspring_to_maternal_immunity.issubset(immune_statuses)

birth_immune_status = {
    immune_status: ('maternal_immunity'
                    if immune_status in have_offspring_to_maternal_immunity
                    else 'susceptible')
    for immune_status in immune_statuses
}

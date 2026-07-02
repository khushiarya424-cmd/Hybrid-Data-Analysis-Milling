function dataCell = generateHealthyDataCell(Tool3DataOrdered)

% Select healthy signals
healthyIdx = [Tool3DataOrdered.Part] <= 2;

healthySignals = Tool3DataOrdered(healthyIdx);

% Create cell array
dataCell = {};

for i = 1:length(healthySignals)

    dataCell{i} = healthySignals(i).y;

end

end
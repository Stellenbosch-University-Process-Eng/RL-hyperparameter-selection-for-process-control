function spSample = step_constrained_SP_sampling(spSample)
    
    % Initialize the set points array
    spSample.SP_samples = zeros(1, spSample.nmberTimes); % Preallocate for efficiency
    
    % Generate the first set point in the middle of the given bounds
    spSample.SP_samples(1) = spSample.setPoint_low + ...
        (spSample.setPoint_high - spSample.setPoint_low)/2;
    
    % Generate subsequent set points with step size limit
    for i = 2:spSample.nmberTimes
        % Generate a random step within the step limit
        step = spSample.stepLim * (2 * rand - 1); % Step in range [-stepLim, stepLim]
        % Calculate the next set point with step constraint
        next_SP = spSample.SP_samples(i-1) + step;
        % Ensure the next set point stays within the bounds
        next_SP = max(spSample.setPoint_low, min(spSample.setPoint_high, next_SP));
        % Assign the next set point
        spSample.SP_samples(i) = next_SP;
    end

end
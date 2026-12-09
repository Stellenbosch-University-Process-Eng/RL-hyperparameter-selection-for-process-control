function [temporal_diff,yrnj,p,State_2] = calculateTemporalDiff(NN,p,State_1,State_2,State_3,nxtState_1,nxtState_2,nxtState_3,R,currentTimeStamp,actor) % updated 
    [V_S_crnt,yrnj] = evaluateCritic(NN,State_1,State_2,State_3);          % evaluate current state-value 
    [V_S_nxt,~] = evaluateCritic(NN,nxtState_1,nxtState_2,nxtState_3);     % evaluate next state-value 
    if ismember(currentTimeStamp,p.explorationStepVec)
        temporal_diff = 0; % do not update parameters 
        State_2 = search_for_new_integral_error(State_1,State_3,actor,p);
        p.nxtModelCoordinate_IntErr = State_2; % set starting value for integral error calculation 
    else
        temporal_diff = R - p.avgR + V_S_nxt - V_S_crnt; % calculate the temporal difference in the average reward setting 
    end
        p = updateAverageReward(p,temporal_diff); % update the approximated average reward
end

% function used to find the new integral error at a step change in the
% artificial state (non-updating transition)
function State_2 = search_for_new_integral_error(State_1,State_3,actor,p)
    yCoordinate = p.minExpl + (p.maxExpl - p.minExpl)*rand(1,1); % search for policy output close to initial steady state 
    scaledErrorCoord = State_1;
    scaledCVDERIVCoord = State_3;
    x_sol = bisection_on_integral_error(actor.NN,scaledErrorCoord,yCoordinate,scaledCVDERIVCoord,p.Point_A,p.Point_B,p.numLoops,p.Tolerance); % find new integral error value 
    if x_sol == (p.Point_A + p.Point_B)/2
        State_2 = 0; % if no solution, reset state to [0,0] 
    else
        State_2 = x_sol; %*(p.upperIntErrBound - p.lowerIntErrBound)+p.lowerIntErrBound; % save new initial state 
    
    end

end
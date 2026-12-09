% function used to update the average reward 
function p = updateAverageReward(p,temporal_diff)
    p.avgR = p.avgR + p.avgRAlpha*temporal_diff; % update for average reward 
end
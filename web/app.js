let mapsInfo = [];
let mapViews = {};

async function loadMap()
{
    mapsInfo = await fetch("/web/map_info.json").then(r => r.json());
}

async function createMapView(mapName)
{
    if (mapViews[mapName])
        return;
    const map = mapsInfo.find(m => m.name === mapName);
    if (!map)
        return;
    const container = document.getElementById("maps-container");
    const div = document.createElement("div");
    div.innerHTML = `
            <h2>${map.name}</h2>
        <canvas
            id="${map.name}"
            width="500"
            height="350">
        </canvas>
    `;
    container.appendChild(div);
    const img = new Image();
    img.src = map.image;
    await img.decode();
    mapViews[mapName] = {
        info: map,
        image: img,
        canvas: document.getElementById(mapName),
        trajectory: []
    };
}

function worldToScreen(map, x, y)
{
    const px = (x - map.origin_x) / map.resolution;
    const py = mapViews[map.name].image.height - ((y - map.origin_y) / map.resolution);

    return {
        x: px,
        y: py
    };
}

async function loop()
{
    try
    {
        const state = await fetch("/live_state.json?" + Date.now()).then(r => r.json());
        document
            .getElementById("step")
            .innerText = state.step;

        for(const worker of state.workers)
        {
            await createMapView(worker.map);
            const view = mapViews[worker.map];
            if (!view)
                continue;
            const canvas = view.canvas;
            const ctx = canvas.getContext("2d");
            const map = view.info;
            const img = view.image;

            view.trajectory.push({
                x: worker.x,
                y: worker.y
            });

            ctx.clearRect(0,0,canvas.width,canvas.height);
            ctx.drawImage(img,0,0,canvas.width,canvas.height);
            
            if (view.trajectory.length > 1)
            {
                ctx.strokeStyle = "red";
                ctx.lineWidth = 2;
                ctx.beginPath();

                let first = worldToScreen(
                    map,
                    view.trajectory[0].x,
                    view.trajectory[0].y
                );
                first.x *= canvas.width / img.width;
                first.y *= canvas.height / img.height;
                ctx.moveTo(first.x, first.y);

                for(const point of view.trajectory)
                {
                    let p = worldToScreen(map, point.x, point.y);
                    p.x *= canvas.width / img.width;
                    p.y *= canvas.height / img.height;
                    ctx.lineTo(p.x, p.y);
                }

                ctx.stroke();
            }

            const current = view.trajectory[view.trajectory.length -1];
            let p = worldToScreen(map, current.x, current.y);
            p.x *= canvas.width / img.width;
            p.y *= canvas.height / img.height;
            ctx.fillStyle="lime";
            ctx.beginPath();
            ctx.arc(p.x, p.y, 6, 0, Math.PI*2);
            ctx.fill();
        }
    } catch(e) {
        console.error(e);
    }

    setTimeout(loop,100);
}

(async () => 
{
    await loadMap(); 
    loop();
})();
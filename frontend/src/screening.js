export async function screenWithMinimum(run, random = Math.random, schedule = setTimeout) {
  const milliseconds = (3 + Math.floor(random() * 3)) * 1000;
  const minimum = new Promise(resolve => schedule(resolve, milliseconds));
  const [state] = await Promise.all([run(), minimum]);
  return state;
}
